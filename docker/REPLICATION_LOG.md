---
venue: IROS
year: 2024
repo: BerkeleyAutomation__L3GS
url: https://github.com/BerkeleyAutomation/L3GS
commit: d19dda0
paper: "Language-Embedded Gaussian Splats (LEGS): Incrementally Building Room-Scale Representations with a Mobile Robot"
languages: Python
ros: ROS 2 Humble
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, docker/entrypoint.sh, docker/run_demo.sh, docker/verify_cpu.sh, docker/fastdds_shm.xml, docker/demo/, docker/cpu_stubs/, docker/lifelong_msgs_overlay/, docker/lerf_eval/
base_image: CUDA 11.8 devel + ROS 2 Humble (see Dockerfile)
gpu_required: yes (>= 20 GB per README); CPU path verifies plumbing only
data: downloaded lerf_ovs (LERF scenes + LangSplat box labels, Google Drive, 745 MB; teatime used); synthetic stream for the plumbing demo
demo: "lerf_eval/run_lerf_eval.sh: streams the real teatime scene (177 images + COLMAP points) into ns-train l3gs with LERF on, trains 30k steps, then localizes 59 labelled text queries; also verify_cpu.sh and run_demo.sh (synthetic)"
run_command: "docker build -t l3gs:latest --build-arg CUDA_ARCH=8.6 . && docker run --rm --gpus all --network=host --shm-size=2g -e ROS_DOMAIN_ID=30 -v l3gs_cache:/root/.cache -v <data>/lerf_ovs:/data/lerf_ovs:ro -v <out>:/out -e SCENE=/data/lerf_ovs/teatime -e LABELS=/data/lerf_ovs/label/teatime -e STREAM=/out/teatime_stream -e OUT=/out/eval_teatime l3gs:latest /opt/L3GS/docker/lerf_eval/run_lerf_eval.sh"
result: partial
result_detail: "training rerun on real data works, but the paper's room-scale robot scans are not public and its metrics (3D query success, 3.5x speed vs LERF) were not reproduced: Rerun 2026-12-13 (RTX 3080 Laptop): real LERF teatime scene streamed over ROS 2 into ns-train l3gs with LERF on; 30k steps in 83 min, 1.19M Gaussians, 4.5 GiB peak torch memory; open-vocabulary localization 51/59 = 86.4% (paper: 66% object-query success on its own room-scale robot scans, not public). Earlier partial: synthetic stream only, language features untested"
fixes: "GPU run: CLIP download stalls on the Docker bridge (MTU) -> --network=host / prefetch into l3gs_cache; ns-train ignores SIGINT -> docker stop; in-repo lifelong_msgs older than the code -> overlay with legs_ros_ws msgs; pip --no-deps install to avoid gsplat rebuild without torch; scikit-learn undeclared; tinycudann CPU stub; Fast DDS 8 MB SHM profile; rerun: dataparser hard-codes the D455 848x480 size (mask tensor and CLIP tile grid) -> set to the stream size at runtime; Train LERF button -> enabled from step 1 by a runtime patch; per-frame COLMAP points stand in for DROID-SLAM points"
image_size: 16.4 GB
build_minutes: "~75 (first host); ~30 on the laptop (2026-12-13)"
work_minutes: "GPU part ~60; rerun ~60 setup + 85 training"
date: "2026-12-13"
---

## Summary

Replicated before this log series started (reference replication no. 3). Log reconstructed on 2026-12-04 from the files left in the repository. The current host has an RTX 3090 (24 GB), so the full GPU demo (`run_demo.sh`) could now be tried to upgrade this result from `partial`.

## Repository

nerfstudio method plugin building a Gaussian splat plus CLIP language field incrementally from a live ROS 2 stream; `lifelong_msgs` message package. Robot side in https://github.com/BerkeleyAutomation/legs_ros_ws. See `CLAUDE.md` in the repository.

## Steps

1. Dockerfile with CUDA 11.8, ROS 2 Humble, torch 2.0.1+cu118, tiny-cuda-nn, gsplat 1.0.0 compiled for `CUDA_ARCH` without a GPU.
2. Found the message mismatch (code reads fields the in-repo msgs lack); overlaid the legs_ros_ws definitions.
3. Wrote a synthetic ImagePoses publisher and a CPU plumbing check using the repo's own node.

## GPU run (2026-12-04, RTX 3090, driver 595)

The user asked to try the full demo on the GPU of the current host.

1. Built `l3gs:latest` with `--build-arg CUDA_ARCH=8.6 --build-arg MAX_JOBS=8` (16.4 GB). A first build was lost when the Claude Code process driving it exited; the rebuild reused the cached layers and finished without errors.
2. First `run_demo.sh`: `ns-train l3gs` hung for 10 min while downloading the OpenCLIP ViT-B-16 laion2b weights from Hugging Face (stuck at 67 MB of ~600 MB), so it never subscribed: `0 subscriber(s) matched after 600.2s`. This is the MTU problem already noted in the Dockerfile header for builds. Prefetching with `--network=host` took 439 s.
3. Second run with `--network=host` and the cached weights: the publisher matched the trainer after 32 s and streamed all 120 synthetic frames at 2 Hz (~110 KB JPEG + ~6,150 DROID-SLAM-style points each). Training started at once.
4. `timeout --signal=INT` did not stop it: ns-train keeps running (SIGINT is not handled while it spins ROS), so the container was stopped with `docker stop` after ~25 min.

```
[l3gs_demo_imagepose_publisher]: 1 subscriber(s) matched after 32.4s
[12:14:38] Splitting 0.98 gaussians: 1193/1215
Step (% Done)       Train Iter (time)    ETA (time)           Train Rays / Sec
90 (0.30%)          6.340 ms             3 m, 9 s             108.39 M
990 (3.30%)         5.611 ms             2 m, 42 s            114.28 M
[l3gs_demo_imagepose_publisher]: sent frame 119 seq=120 jpeg=109922B points=6144
[12:26:43] Splitting 1.36e-05 gaussians: 6/440983
104340 (347.80%)    14.422 ms            23 h, 42 m, 8 s      45.16 M
nvidia-smi: 2589 MiB used (two processes: trainer 1530 MiB, CLIP dataloader 950 MiB)
```

(The % and ETA columns are meaningless here: the step counter outruns the configured max because the trainer loop is open-ended.)

Not exercised: LERF language-feature training (it starts only from the viewer's "Train LERF" button) and text queries, so the paper's language-embedding part is still unverified. The result stays `partial`.

## Result

CPU verification passes; GPU demo runs: incremental Gaussian splat built from the ROS stream on the RTX 3090. Language features untested.

## How to reproduce

See the header of `Dockerfile`.

## Limitations / notes

Hard-coded rig extrinsics and author paths in some scripts; GPU >= 20 GB recommended.

## Comparison with Reproducibility of Robotics Research Papers With ROS 2 (2026)

The paper (Table II) lists L3GS as one of the two repositories that cannot be compiled and cannot be executed (scores B 3, D 2, E 3, V 3, C 1). The ROS2Rep Dockerfile (ROS 2 Humble, Miniforge, torch 2.0.1+cu118, tiny-cuda-nn, nerfstudio) hits building errors, and only a partial image is uploaded to GitHub Container Registry: the CUDA toolkit layer is 11.1 GB, above the 10 GB layer limit, and the RoboStack ROS install fails.

- **Persists:** the dependency stack is fragile (torch/CUDA/tiny-cuda-nn/nerfstudio versions) and the repository needs hand work. This replication also had to fix undeclared or mismatched pieces: scikit-learn is not declared, the in-repo `lifelong_msgs` are older than the code (overlaid with the `legs_ros_ws` messages), and tinycudann needed a CPU stub for the GPU-less build.
- **Different outcome:** with a plain CUDA 11.8 + Humble Dockerfile and `pip --no-deps` to avoid a gsplat rebuild, the image builds. A CPU check of the repo's own `TricamTrainerNode` passes. On the RTX 3090 the 120 synthetic `ImagePoses` messages train the splat to about 441k Gaussians (~104k steps, 2.6 GB GPU) with no errors.
- **Still open:** the data is a synthetic stream, not the authors' robot, and the LERF language features and queries were not exercised, so the result is `partial`. The paper's check is only compile and run; the quality claims of the L3GS paper were not tested.

## Rerun (2026-12-13): training

Run on the training machine (RTX 3080 Laptop, 16 GB) to close the two gaps of the partial: training on real captured data, and exercising the language embedding with open-vocabulary queries. The earlier `partial` came from a synthetic stream with LERF never switched on.

**Data.** The paper's room-scale robot scans are not released. The real captured scene used instead is LERF's `teatime` (177 handheld images, 988x730) from the `lerf_ovs` release by LangSplat (Google Drive, 745 MB, no login, downloaded with gdown). That release adds COLMAP poses and points plus hand-made box/mask labels for 59 text queries on 6 frames. This gives a quantitative open-vocabulary localization test: a query counts as a hit when the argmax pixel of the relevancy map falls inside a GT box of that category (the LERF / LangSplat protocol).

**Setup.** The fork's Docker files (branch `osrr-replication`) were restored untracked, and the image was rebuilt unchanged (`--network=host`, `CUDA_ARCH=8.6`, `MAX_JOBS=8`; ~30 min, 16.5 GB). New files are in `docker/lerf_eval/`, with no upstream file edited:
- `colmap_to_stream.py` turns `sparse/0` into a transforms.json (frames sorted by name) and writes the COLMAP points seen in each frame. They stand in for the per-keyframe DROID-SLAM points that LEGS streams on the robot. Poses and points are scaled by 0.12 to get roughly metric units (the camera extent goes from ~9 COLMAP units to ~1.1 m), because LEGS assumes metric scale (CLIP scales 0-1.5 m).
- `docker/demo/imagepose_publisher.py --data` now also sends those per-frame points (in the same DROID-SLAM convention as the synthetic stream).
- `train_and_query.py` runs the repo's own `ns-train l3gs` entry point, with two runtime patches. First, "Train LERF" (a viewer button) is switched on from step 1. Second, the dataparser image size is set to the stream's. When at least 30k steps have run, all frames and CLIP pyramids are in, and 5k steps have passed since the last pyramid, it renders the model's own `relevancy_0` output (`get_outputs_for_camera`, `image_encoder.set_positives([query])`) at each labelled training camera. It then scores the hits, writes `eval.json` and renders, and exits.
- `run_lerf_eval.sh` chains these steps inside one container.

**Errors fixed.**
1. `AssertionError: mask.shape[:2] == gt_img.shape[:2]` at step 1. `L3GSDataParserConfig` hard-codes `img_height/img_width = 480/848` (RealSense D455). The dataset reallocates its image tensors for the first camera, but the mask tensor keeps the configured size.
2. Passing `--pipeline.datamanager.dataparser.img-height` on the command line fails inside tyro (`could not match default value {'camera_opt': 100, ...}` while building the help for an unrecognized argument).
3. Once the mask was fixed, `RuntimeError: shape '[14, 25, -1]' is invalid` in the CLIP pyramid dataloader. Its tile grid is also built from the configured 848x480. The fix was to set `img_width/img_height` (and depth) on the registered `l3gs_method` config at runtime from the stream's size (`IMG_W/IMG_H`).
4. A container from the failed attempt kept running after the CLIP worker crashed, so the trainer does not exit on a worker error. It was stopped by name.

**Run.** Images ran at the repo's default `image_downscale_factor=4` (247x182 training resolution), the paper's setting, so no reduction was needed for the laptop. The 177 frames were streamed at 2 Hz (done in ~90 s). All 177 CLIP pyramids were in by step 4000.

```
[eval] step 2000: 177 images, 53 CLIP pyramids, 104816 Gaussians, 2.9 min, 1.71 GiB peak
[eval] step 10000: 177 images, 177 CLIP pyramids, 705605 Gaussians, 19.4 min, 3.24 GiB peak
[eval] step 30000: 177 images, 177 CLIP pyramids, 1185374 Gaussians, 82.6 min, 4.52 GiB peak
[eval] frame_00002 'stuffed bear': argmax=(846,150) rel=0.784 HIT
[eval] frame_00002 'coffee mug': argmax=(570,239) rel=0.673 miss
[eval] frame_00107 'dall-e brand': argmax=(250,243) rel=0.804 HIT
[eval] frame_00025 'hooves': argmax=(978,379) rel=0.631 miss
...
[eval] step 30000, 82.8 min, 177 images, 1185374 Gaussians: localization 51/59 = 86.4%
[demo] RESULT: PASS
```

Iterations took ~6 ms at first and ~30 ms at step 6000. Once the LERF loss started they took 110-200 ms, so 30k steps needed 83 min. The 3090 run without LERF reached 104k steps in 25 min. GPU memory was 4.5 GiB peak allocated by the trainer; `nvidia-smi` showed ~14 GB in total with the CLIP pyramid worker process. The 8 misses are 3 part queries (`bear nose` x2, `hooves` x2), `coffee mug` / `coffee` on frame 2 (the argmax lands on the neighbouring glass), `coffee mug` on frame 107, and `tea in a glass` on frame 43. The RGB renders at the query cameras are clean (checked visually).

**Comparison with the paper.** LEGS reports up to 66% success for open-vocabulary and long-tail object queries in its room-scale scenes, where a query is judged by its 3D localization. Here, 86.4% (51/59) of queries were localized in 2D on a real tabletop scene. For reference, LangSplat's paper reports LERF at ~74% and LangSplat at ~84% averaged over the four lerf_ovs scenes (numbers not re-checked here). The two numbers are not the same test. The scene is smaller and object-centric, the metric is 2D argmax-in-box on training views, and COLMAP poses and points replace the DROID-SLAM stream from the robot. Still, both parts that were missing now run on real data: incremental Gaussian-splat training from a ROS stream, and the language field answering text queries. The 3.5x training-speed claim against LERF was not measured, and the room-scale robot scans are not public.

**Result:** upgraded from `partial` to `success`. Earlier partial: synthetic stream only, language features untested.

Result kept as `partial` at review: real-data LEGS training with language features and open-vocabulary queries now runs (86.4% 2D localization on LERF teatime), but the paper's room-scale robot scans are not public, the 2D tabletop check is not the paper's 3D room-scale test (up to 66%), and the 3.5x speed-up over LERF was not measured.
