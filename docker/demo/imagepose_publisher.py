#!/usr/bin/env python3
"""Stand-in for the LEGS robot/DROID-SLAM stack: publishes lifelong_msgs/ImagePoses.

`ns-train l3gs` (l3gs/L3GS_trainer.py, TricamTrainerNode) subscribes to
/camera/color/imagepose and only uses image_poses[0] plus `points`/`colors`
(a DROID-SLAM point cloud expressed in the first camera's OpenCV frame).
In the real system those messages come from
BerkeleyAutomation/legs_ros_ws droid_slam_ros/...subscriber_node_prime.py.

Two sources:
  * synthetic (default): a ray-cast scene (checkerboard floor, wall, spheres)
    seen from a camera orbit, with exact metric depth and poses. CPU only.
  * --data DIR: a nerfstudio-format dataset (transforms.json + images), e.g.
    from `ns-download-data nerfstudio --capture-name poster`. No depth/points.

Poses are published as camera-to-world in the nerfstudio/OpenGL convention
(x right, y up, looking down -z), which is what ros_pose_to_nerfstudio() in
L3GS_trainer.py turns back into a 3x4 matrix.
"""
import argparse
import json
import math
import os
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Point, Pose, Quaternion
from lifelong_msgs.msg import ImagePose, ImagePoses
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

TOPIC = "/camera/color/imagepose"


def rotmat_to_quat_xyzw(R):
    """Rotation matrix -> quaternion (x, y, z, w)."""
    m = R
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w, x = 0.25 * s, (m[2, 1] - m[1, 2]) / s
        y, z = (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w, x = (m[2, 1] - m[1, 2]) / s, 0.25 * s
        y, z = (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w, x = (m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s
        y, z = 0.25 * s, (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w, x = (m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s
        y, z = (m[1, 2] + m[2, 1]) / s, 0.25 * s
    return np.array([x, y, z, w])


def look_at_c2w(eye, target, up=np.array([0.0, 0.0, 1.0])):
    """OpenGL-style camera-to-world (camera looks along -z)."""
    fwd = target - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    cam_up = np.cross(right, fwd)
    c2w = np.eye(4)
    c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = right, cam_up, -fwd, eye
    return c2w


class SyntheticScene:
    """Tiny numpy ray caster: floor z=0, wall x=-2.5, three spheres."""

    SPHERES = [  # center, radius, rgb
        (np.array([0.0, 0.0, 0.5]), 0.5, (220, 40, 40)),
        (np.array([1.0, 0.8, 0.35]), 0.35, (40, 180, 60)),
        (np.array([-0.8, -0.9, 0.3]), 0.3, (40, 80, 220)),
    ]

    def __init__(self, w, h, fx, fy, cx, cy):
        self.w, self.h = w, h
        self.fx, self.fy, self.cx, self.cy = fx, fy, cx, cy
        u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        # OpenGL camera-frame ray directions (z = -1 plane)
        self.dirs_cam = np.stack([(u - cx) / fx, -(v - cy) / fy, -np.ones_like(u)], -1).reshape(-1, 3)

    def render(self, c2w):
        R, o = c2w[:3, :3], c2w[:3, 3]
        d = self.dirs_cam @ R.T  # not normalised: t is then the optical-axis depth
        n = d.shape[0]
        t_best = np.full(n, np.inf)
        rgb = np.zeros((n, 3))
        # floor z = 0 (checkerboard)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = -o[2] / d[:, 2]
        hit = (t > 0) & (t < t_best)
        p = o + t[:, None] * d
        chk = ((np.floor(p[:, 0] * 2) + np.floor(p[:, 1] * 2)) % 2 == 0)
        col = np.where(chk[:, None], [[200, 200, 190]], [[70, 70, 90]])
        rgb[hit], t_best[hit] = col[hit], t[hit]
        # wall x = -2.5 (vertical stripes)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (-2.5 - o[0]) / d[:, 0]
        p = o + t[:, None] * d
        hit = (t > 0) & (t < t_best) & (p[:, 2] < 2.5)
        stripe = (np.floor(p[:, 1] * 3) % 2 == 0)
        col = np.where(stripe[:, None], [[230, 180, 60]], [[120, 60, 140]])
        rgb[hit], t_best[hit] = col[hit], t[hit]
        # spheres (simple Lambert shading)
        light = np.array([0.4, 0.3, 0.85])
        light /= np.linalg.norm(light)
        for c, r, base in self.SPHERES:
            oc = o - c
            a = np.einsum("ij,ij->i", d, d)
            b = 2 * d @ oc
            cc = oc @ oc - r * r
            disc = b * b - 4 * a * cc
            ok = disc > 0
            t = np.full(n, np.inf)
            t[ok] = (-b[ok] - np.sqrt(disc[ok])) / (2 * a[ok])
            hit = (t > 0) & (t < t_best)
            nrm = (o + t[hit, None] * d[hit] - c) / r
            shade = 0.35 + 0.65 * np.clip(nrm @ light, 0, 1)
            rgb[hit], t_best[hit] = np.array(base)[None] * shade[:, None], t[hit]
        sky = ~np.isfinite(t_best) | (t_best > 15.0)  # treat the far floor as background
        rgb[sky] = (150, 190, 235)
        depth = np.where(sky, 0.0, t_best)
        return (rgb.reshape(self.h, self.w, 3).astype(np.uint8),
                depth.reshape(self.h, self.w))

    def backproject_world(self, depth, rgb, c2w, stride=8):
        """Sample world points from a depth map (OpenGL c2w)."""
        d = depth[::stride, ::stride].reshape(-1)
        dirs = self.dirs_cam.reshape(self.h, self.w, 3)[::stride, ::stride].reshape(-1, 3)
        cols = rgb[::stride, ::stride].reshape(-1, 3) / 255.0
        keep = d > 0
        p_cam = dirs[keep] * d[keep, None]
        p_world = p_cam @ c2w[:3, :3].T + c2w[:3, 3]
        return p_world, cols[keep]


class ImagePosePublisher(Node):
    def __init__(self, args):
        super().__init__("l3gs_demo_imagepose_publisher")
        qos = QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE,
                         history=HistoryPolicy.KEEP_LAST)
        self.pub = self.create_publisher(ImagePoses, TOPIC, qos)
        self.args = args
        self.bridge = CvBridge()
        self.frames = self._load_dataset(args.data) if args.data else None
        if self.frames is None:
            w, h = args.width, args.height
            f = 0.505 * w  # ~80 deg horizontal FOV, similar to the D455
            self.intr = dict(w=w, h=h, fl_x=f, fl_y=f, cx=w / 2, cy=h / 2)
            self.scene = SyntheticScene(w, h, f, f, w / 2, h / 2)
            self.n = args.num_frames
        else:
            self.n = len(self.frames)
        self.c2w0 = None
        self.i = 0
        self.sent = 0
        self.done = False
        self.timer = None

    def start(self):
        # Created only after subscribers matched: timers fire inside spin_once,
        # and samples published before matching are lost (volatile durability).
        self.timer = self.create_timer(1.0 / self.args.rate, self.tick)
        self.get_logger().info(
            f"publishing {self.n} frames on {TOPIC} at {self.args.rate} Hz "
            f"({'dataset ' + self.args.data if self.args.data else 'synthetic scene'})")

    def _load_dataset(self, root):
        meta = json.load(open(os.path.join(root, "transforms.json")))
        frames = []
        for fr in meta["frames"][:: self.args.stride]:
            intr = {k: fr.get(k, meta.get(k)) for k in ("w", "h", "fl_x", "fl_y", "cx", "cy")}
            fp = fr["file_path"]
            if self.args.downscale > 1:
                alt = os.path.join(os.path.dirname(fp) + f"_{self.args.downscale}", os.path.basename(fp))
                if os.path.exists(os.path.join(root, alt)):
                    fp = alt
            pf = fr.get("points_file")
            frames.append((os.path.join(root, fp), np.array(fr["transform_matrix"], dtype=np.float64), intr,
                           os.path.join(root, pf) if pf else None))
        return frames

    def _synthetic_c2w(self, i):
        ang = 2 * math.pi * i / max(self.n, 1) * self.args.orbits
        eye = np.array([3.2 * math.cos(ang), 3.2 * math.sin(ang), 1.4 + 0.3 * math.sin(3 * ang)])
        return look_at_c2w(eye, np.array([0.0, 0.0, 0.4]))

    def tick(self):
        if self.i >= self.n:
            if not self.args.loop:
                self.get_logger().info(f"done: published {self.sent} ImagePoses messages")
                self.timer.cancel()
                self.done = True
                return
            self.i = 0
        msg = ImagePoses()
        ip = ImagePose()
        if self.frames is None:
            c2w = self._synthetic_c2w(self.i)
            rgb, depth = self.scene.render(c2w)
            intr = self.intr
            if self.c2w0 is None:
                self.c2w0 = c2w
            if self.args.points:
                pw, cols = self.scene.backproject_world(depth, rgb, c2w)
                # DROID-SLAM convention used by deproject_droidslam_point_cloud():
                # points in the *first* camera frame, OpenCV axes (y down, z fwd).
                p0 = (pw - self.c2w0[:3, 3]) @ self.c2w0[:3, :3]
                p0[:, 1] *= -1
                p0[:, 2] *= -1
                msg.points = p0.reshape(-1).astype(np.float64).tolist()
                msg.colors = cols.reshape(-1).astype(np.float64).tolist()
            depth_mm = np.clip(depth * 1000.0, 0, 65535).astype(np.uint16)
        else:
            path, c2w, intr, pfile = self.frames[self.i]
            if self.c2w0 is None:
                self.c2w0 = c2w
            if pfile and self.args.points:
                # per-frame 3D points (e.g. COLMAP points seen in this frame),
                # same DROID-SLAM convention as the synthetic stream above.
                pz = np.load(pfile)
                p0 = (pz["xyz"] - self.c2w0[:3, 3]) @ self.c2w0[:3, :3]
                p0[:, 1] *= -1
                p0[:, 2] *= -1
                msg.points = p0.reshape(-1).astype(np.float64).tolist()
                msg.colors = pz["rgb"].reshape(-1).astype(np.float64).tolist()
            bgr = cv2.imread(path, cv2.IMREAD_COLOR)
            if bgr is None:
                self.get_logger().warn(f"cannot read {path}")
                self.i += 1
                return
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            sx, sy = w / float(intr["w"] or w), h / float(intr["h"] or h)
            intr = dict(w=w, h=h, fl_x=intr["fl_x"] * sx, fl_y=intr["fl_y"] * sy,
                        cx=intr["cx"] * sx, cy=intr["cy"] * sy)
            depth_mm = np.zeros((h, w), np.uint16)  # no depth available
        # The trainer decodes img with compressed_imgmsg_to_cv2(..., 'rgb8'),
        # i.e. it expects a BGR JPEG like cv2_to_compressed_imgmsg produces.
        ip.img = self.bridge.cv2_to_compressed_imgmsg(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), dst_format="jpg")
        ip.depth = self.bridge.cv2_to_imgmsg(depth_mm, encoding="16UC1")
        ip.w, ip.h = int(intr["w"]), int(intr["h"])
        ip.fl_x, ip.fl_y = float(intr["fl_x"]), float(intr["fl_y"])
        ip.cx, ip.cy = float(intr["cx"]), float(intr["cy"])
        ip.k1 = ip.k2 = ip.k3 = 0.0
        ip.camera_model = "OPENCV"
        q = rotmat_to_quat_xyzw(c2w[:3, :3])
        t = c2w[:3, 3]
        ip.pose = Pose(position=Point(x=float(t[0]), y=float(t[1]), z=float(t[2])),
                       orientation=Quaternion(x=float(q[0]), y=float(q[1]), z=float(q[2]), w=float(q[3])))
        msg.image_poses = [ip]
        msg.got_prev_poses = False
        self.pub.publish(msg)
        self.sent += 1
        self.get_logger().info(
            f"sent frame {self.i} seq={self.sent} jpeg={len(ip.img.data)}B points={len(msg.points) // 3}")
        self.i += 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="nerfstudio dataset dir (transforms.json); default: synthetic scene")
    ap.add_argument("--rate", type=float, default=2.0, help="Hz (LEGS publishes keyframes at a few Hz)")
    ap.add_argument("--num-frames", type=int, default=120, help="synthetic frames per pass")
    ap.add_argument("--orbits", type=float, default=1.0, help="synthetic orbits per pass")
    ap.add_argument("--width", type=int, default=848)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--no-points", dest="points", action="store_false",
                    help="do not attach a DROID-SLAM-style point cloud")
    ap.add_argument("--stride", type=int, default=1, help="dataset: use every Nth frame")
    ap.add_argument("--downscale", type=int, default=1, help="dataset: prefer images_N/ folder")
    ap.add_argument("--loop", action="store_true", help="repeat forever")
    ap.add_argument("--wait-subscribers", type=float, default=30.0,
                    help="seconds to wait for a subscriber before starting (0 = don't wait)")
    args = ap.parse_args()

    rclpy.init()
    node = ImagePosePublisher(args)
    t0 = time.time()
    if args.wait_subscribers > 0:
        while node.count_subscribers(TOPIC) == 0 and time.time() - t0 < args.wait_subscribers:
            rclpy.spin_once(node, timeout_sec=0.2)
        nsub = node.count_subscribers(TOPIC)
        node.get_logger().info(f"{nsub} subscriber(s) matched after {time.time() - t0:.1f}s")
        if nsub == 0:
            node.get_logger().warn("no subscriber matched; publishing anyway")
        time.sleep(1.0)  # let discovery settle on both sides before the first sample
    node.start()
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    # give reliable QoS a moment to flush the last samples
    end = time.time() + 2.0
    while time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
