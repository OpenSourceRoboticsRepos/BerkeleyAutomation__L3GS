#!/usr/bin/env python3
"""CPU-only check of the ROS 2 -> L3GS data path (no GPU, no training).

Uses the repo's real TricamTrainerNode (l3gs/L3GS_trainer.py) with a stub
trainer, so the subscription, topic, message type and queue tuple layout are
exactly those of `ns-train l3gs`. Every received message is then decoded the
way Trainer.process_image() does it (compressed RGB, 16UC1 depth,
ros_pose_to_nerfstudio, nerfstudio Cameras) and the attached point cloud is
pushed through Trainer.deproject_droidslam_point_cloud() on the CPU.

Exit code 0 if exactly --expect messages arrived and all of them decoded OK.
"""
import argparse
import sys
import time
import types

import numpy as np
import torch
import rclpy

from l3gs.L3GS_trainer import (TricamTrainerNode, Trainer, ros_pose_to_nerfstudio)
from nerfstudio.cameras.cameras import Cameras, CameraType
from nerfstudio.cameras.camera_utils import get_distortion_params
from cv_bridge import CvBridge


class StubTrainer:
    def __init__(self):
        self.image_add_callback_queue = []
        self.localized_coords = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expect", type=int, default=10, help="messages required for success")
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--drain", type=float, default=3.0, help="seconds to keep listening after --expect")
    ap.add_argument("--downscale", type=int, default=4, help="TrainerConfig.image_downscale_factor")
    args = ap.parse_args()

    rclpy.init()
    stub = StubTrainer()
    node = TricamTrainerNode(stub)  # same class ns-train l3gs instantiates
    bridge = CvBridge()
    first_c2w = None
    ok = n = 0
    max_floor_err = 0.0
    t0 = time.time()
    print(f"[check] TricamTrainerNode up, subscribed to "
          f"{node.subscription_.topic_name} ({node.subscription_.msg_type.__name__})", flush=True)
    drain_until = None
    while time.time() - t0 < args.timeout:
        if n >= args.expect:
            # keep listening briefly so that extra (unexpected) messages are counted too
            drain_until = drain_until or time.time() + args.drain
            if time.time() > drain_until:
                break
        rclpy.spin_once(node, timeout_sec=0.1)
        while stub.image_add_callback_queue:
            msg, points, colors, prev_poses, pp_sig, cam_lr = stub.image_add_callback_queue.pop(0)
            n += 1
            # --- what Trainer.process_image() does with the message ---
            img = torch.tensor(bridge.compressed_imgmsg_to_cv2(msg.img, "rgb8"), dtype=torch.float32) / 255.0
            depth = torch.tensor(bridge.imgmsg_to_cv2(msg.depth, "16UC1").astype(np.int16), dtype=torch.int16) / 1000.0
            c2w = ros_pose_to_nerfstudio(msg.pose)
            ds = args.downscale
            cam = Cameras(c2w, torch.tensor([msg.fl_x]) / ds, torch.tensor([msg.fl_y]) / ds,
                          torch.tensor([msg.cx]) / ds, torch.tensor([msg.cy]) / ds,
                          torch.tensor([msg.w]) // ds, torch.tensor([msg.h]) // ds,
                          get_distortion_params(k1=msg.k1, k2=msg.k2, k3=msg.k3),
                          CameraType.PERSPECTIVE, metadata={"camlr": cam_lr}).reshape(())
            assert img.shape == (msg.h, msg.w, 3), img.shape
            assert c2w.shape == (3, 4)
            if first_c2w is None:
                first_c2w = c2w
            info = ""
            if points:
                # --- Trainer.deproject_droidslam_point_cloud() on CPU ---
                fake_self = types.SimpleNamespace(pipeline=types.SimpleNamespace(datamanager=types.SimpleNamespace(
                    train_dataparser_outputs=types.SimpleNamespace(
                        dataparser_scale=1.0, dataparser_transform=torch.eye(4)[:3]))))
                frame1 = types.SimpleNamespace(camera_to_worlds=first_c2w)
                P, C = Trainer.deproject_droidslam_point_cloud(
                    fake_self, colors, points, frame1, num_samples=200, device="cpu")
                # synthetic scene: every point lies on/above the floor (z=0), wall x>=-2.5
                floor_err = float(torch.clamp(-P[:, 2], min=0).max())
                max_floor_err = max(max_floor_err, floor_err)
                assert floor_err < 0.05 and float(P[:, 0].min()) > -2.55, (floor_err, P.min(0))
                info = f" deprojected={tuple(P.shape)} z_min={float(P[:, 2].min()):.3f}"
            ok += 1
            print(f"[check] msg {n}: img={tuple(img.shape)} depth={tuple(depth.shape)} "
                  f"max_depth={float(depth.max()):.2f}m cam_lr={cam_lr} got_prev_poses={pp_sig} "
                  f"t={c2w[:, 3].numpy().round(2).tolist()} cam(h,w)=({int(cam.height)},{int(cam.width)})"
                  f"{info}", flush=True)
    node.destroy_node()
    rclpy.try_shutdown()
    print(f"[check] received {n} messages, {ok} decoded OK in {time.time() - t0:.1f}s "
          f"(max floor violation {max_floor_err:.4f} m)", flush=True)
    sys.exit(0 if n == args.expect and ok == n else 1)


if __name__ == "__main__":
    main()
