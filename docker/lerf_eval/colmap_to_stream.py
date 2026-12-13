"""Convert a COLMAP scene (e.g. a lerf_ovs scene: images/ + sparse/0) into the
nerfstudio-style transforms.json read by imagepose_publisher.py --data, plus one
.npz per frame with the COLMAP 3D points seen in that frame (stand-in for the
per-keyframe DROID-SLAM points LEGS streams from the robot).

Frames are sorted by file name, so the trainer's dataset index i is frame i.
World points and camera poses share one frame (COLMAP world, metric scale
unknown): --scale multiplies both (LEGS assumes metric units).
"""
import argparse
import json
import os

import numpy as np
from nerfstudio.data.utils import colmap_parsing_utils as cu


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scene", help="dir with images/ and sparse/0/")
    ap.add_argument("out", help="output dir (transforms.json + points/)")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--max-points", type=int, default=8000)
    a = ap.parse_args()
    sp = os.path.join(a.scene, "sparse", "0")
    cams = cu.read_cameras_binary(os.path.join(sp, "cameras.bin"))
    ims = cu.read_images_binary(os.path.join(sp, "images.bin"))
    pts = cu.read_points3D_binary(os.path.join(sp, "points3D.bin"))
    os.makedirs(os.path.join(a.out, "points"), exist_ok=True)
    rng = np.random.default_rng(0)
    frames = []
    for im in sorted(ims.values(), key=lambda x: x.name):
        cam = cams[im.camera_id]
        p = cam.params
        if cam.model in ("PINHOLE", "OPENCV"):
            fx, fy, cx, cy = p[0], p[1], p[2], p[3]
        else:  # SIMPLE_PINHOLE / SIMPLE_RADIAL
            fx = fy = p[0]
            cx, cy = p[1], p[2]
        w2c = np.eye(4)
        w2c[:3, :3] = cu.qvec2rotmat(im.qvec)
        w2c[:3, 3] = im.tvec
        c2w = np.linalg.inv(w2c)
        c2w[:3, 1:3] *= -1  # OpenCV -> OpenGL camera axes (nerfstudio)
        c2w[:3, 3] *= a.scale
        ids = [i for i in im.point3D_ids if i in pts]
        if len(ids) > a.max_points:
            ids = list(rng.choice(ids, a.max_points, replace=False))
        xyz = np.array([pts[i].xyz for i in ids], np.float64).reshape(-1, 3) * a.scale
        rgb = np.array([pts[i].rgb for i in ids], np.float64).reshape(-1, 3) / 255.0
        stem = os.path.splitext(im.name)[0]
        np.savez(os.path.join(a.out, "points", stem + ".npz"), xyz=xyz, rgb=rgb)
        frames.append(dict(file_path=os.path.join(os.path.abspath(a.scene), "images", im.name),
                           transform_matrix=c2w.tolist(), w=int(cam.width), h=int(cam.height),
                           fl_x=fx, fl_y=fy, cx=cx, cy=cy,
                           points_file=os.path.join("points", stem + ".npz")))
    with open(os.path.join(a.out, "transforms.json"), "w") as f:
        json.dump({"frames": frames}, f, indent=1)
    cpos = np.array([np.array(fr["transform_matrix"])[:3, 3] for fr in frames])
    print(f"{len(frames)} frames; camera extent {np.ptp(cpos, axis=0)}; "
          f"mean points/frame {np.mean([len(np.load(os.path.join(a.out, fr['points_file']))['xyz']) for fr in frames]):.0f}")


if __name__ == "__main__":
    main()
