"""Headless LEGS training + open-vocabulary localization check.

Runs `ns-train l3gs` (the repo's trainer, fed over ROS 2 by
imagepose_publisher.py) with two unattended changes made by patching the
Trainer class at runtime (no repo file is edited):
  * "Train LERF" is switched on from the start (normally a viewer button);
  * once all STREAM_FRAMES images and their CLIP pyramids are in and at least
    MIN_STEPS steps have run (plus SETTLE_STEPS after the last CLIP pyramid),
    the language field is queried on every annotated frame of a lerf_ovs
    label dir: for each object category the model's own relevancy render
    (get_outputs_for_camera -> relevancy_0) is computed at that training
    camera, and the query counts as localized if the relevancy argmax pixel
    lies inside one of the category's ground-truth boxes (the LERF / LangSplat
    localization protocol). Results go to OUT_DIR, then the process exits.

Env: STREAM_JSON (transforms.json written by colmap_to_stream.py), LABEL_DIR,
OUT_DIR, STREAM_FRAMES, MIN_STEPS (default 30000), SETTLE_STEPS (default 5000).
"""
import glob
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

from l3gs import L3GS_trainer as T

MIN_STEPS = int(os.environ.get("MIN_STEPS", "30000"))
SETTLE = int(os.environ.get("SETTLE_STEPS", "5000"))
N_FRAMES = int(os.environ["STREAM_FRAMES"])
OUT_DIR = os.environ["OUT_DIR"]
state = {"t0": None, "last_clip_step": 0, "n_clip": 0}

_orig_iter = T.Trainer.train_iteration
_orig_add_clip = None


def _evaluate(tr, step):
    model = tr.pipeline.model
    enc = model.image_encoder
    ds = tr.pipeline.datamanager.train_dataset
    names = [os.path.splitext(os.path.basename(f["file_path"]))[0]
             for f in json.load(open(os.environ["STREAM_JSON"]))["frames"]]
    os.makedirs(OUT_DIR, exist_ok=True)
    results = []
    model.eval()
    for lab in sorted(glob.glob(os.path.join(os.environ["LABEL_DIR"], "*.json"))):
        stem = os.path.splitext(os.path.basename(lab))[0]
        if stem not in names:
            print(f"[eval] {stem}: not in stream, skipped", flush=True)
            continue
        idx = names.index(stem)
        meta = json.load(open(lab))
        W, H = meta["info"]["width"], meta["info"]["height"]
        boxes = {}
        for ob in meta["objects"]:
            boxes.setdefault(ob["category"], []).append(ob["bbox"])
        cam = ds.cameras[idx:idx + 1]
        with torch.no_grad():
            rgb = model.get_outputs_for_camera(cam)["rgb"]
        Image.fromarray((rgb.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)).save(
            os.path.join(OUT_DIR, f"{stem}_render.png"))
        for cat, bbs in boxes.items():
            enc.set_positives([cat])
            with torch.no_grad():
                out = model.get_outputs_for_camera(cam)
            rel = out["relevancy_0"][..., 0].float().cpu().numpy()
            h, w = rel.shape
            v, u = np.unravel_index(np.argmax(rel), rel.shape)
            x, y = (u + 0.5) * W / w, (v + 0.5) * H / h
            hit = any(b[0] <= x <= b[2] and b[1] <= y <= b[3] for b in bbs)
            results.append(dict(frame=stem, query=cat, hit=bool(hit), x=float(x), y=float(y),
                                max_rel=float(rel.max()), boxes=bbs))
            print(f"[eval] {stem} '{cat}': argmax=({x:.0f},{y:.0f}) rel={rel.max():.3f} "
                  f"{'HIT' if hit else 'miss'}", flush=True)
    n = len(results)
    acc = sum(r["hit"] for r in results) / max(n, 1)
    summary = dict(step=step, train_minutes=(time.time() - state["t0"]) / 60,
                   n_gaussians=int(model.num_points), images=len(ds),
                   clip_pyramids=state["n_clip"], queries=n, localization_accuracy=acc,
                   results=results)
    json.dump(summary, open(os.path.join(OUT_DIR, "eval.json"), "w"), indent=1)
    print(f"[eval] step {step}, {summary['train_minutes']:.1f} min, {len(ds)} images, "
          f"{summary['n_gaussians']} Gaussians: localization {sum(r['hit'] for r in results)}/{n} "
          f"= {100 * acc:.1f}%", flush=True)
    print(f"[demo] RESULT: {'PASS' if n > 0 else 'FAIL'}", flush=True)


def _patched_iter(self, step):
    if state["t0"] is None:
        state["t0"] = time.time()
        self.train_lerf = True
        print("[eval] LERF training enabled from the start", flush=True)
        orig = self.pipeline.add_to_clip

        def counted(clip, s):
            state["n_clip"] += 1
            state["last_clip_step"] = s
            return orig(clip, s)
        self.pipeline.add_to_clip = counted
    out = _orig_iter(self, step)
    if step % 2000 == 0:
        print(f"[eval] step {step}: {len(self.pipeline.datamanager.train_dataset)} images, "
              f"{state['n_clip']} CLIP pyramids, {int(self.pipeline.model.num_points)} Gaussians, "
              f"{(time.time() - state['t0']) / 60:.1f} min, "
              f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB peak", flush=True)
    if (step >= MIN_STEPS and len(self.pipeline.datamanager.train_dataset) >= N_FRAMES
            and state["n_clip"] >= N_FRAMES and step - state["last_clip_step"] >= SETTLE):
        _evaluate(self, step)
        sys.stdout.flush()
        os._exit(0)
    return out


T.Trainer.train_iteration = _patched_iter

# The dataparser hard-codes the robot camera size (848x480, RealSense D455);
# the dataset mask tensor and the CLIP pyramid tiling are sized from it, so a
# stream of another resolution fails (mask shape assert / CLIP tile reshape).
# Set it to the streamed image size (IMG_W x IMG_H) on the registered method config.
from l3gs import L3GS_config  # noqa: E402

_dp = L3GS_config.l3gs_method.config.pipeline.datamanager.dataparser
_dp.img_width = _dp.depth_width = int(os.environ.get("IMG_W", _dp.img_width))
_dp.img_height = _dp.depth_height = int(os.environ.get("IMG_H", _dp.img_height))
print(f"[eval] dataparser image size {_dp.img_width}x{_dp.img_height}", flush=True)

if __name__ == "__main__":
    from nerfstudio.scripts.train import entrypoint
    sys.argv = ["ns-train", "l3gs"] + sys.argv[1:]
    entrypoint()
