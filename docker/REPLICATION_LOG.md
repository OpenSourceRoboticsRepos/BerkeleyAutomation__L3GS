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
replication_files: CLAUDE.md, Dockerfile, docker/entrypoint.sh, docker/run_demo.sh, docker/verify_cpu.sh, docker/fastdds_shm.xml, docker/demo/, docker/cpu_stubs/, docker/lifelong_msgs_overlay/
base_image: CUDA 11.8 devel + ROS 2 Humble (see Dockerfile)
gpu_required: yes (>= 20 GB per README); CPU path verifies plumbing only
data: synthetic (ray-cast scene published as ImagePoses) or a nerfstudio dataset
demo: "verify_cpu.sh: repo's TricamTrainerNode decodes 20 ImagePoses messages and deprojects points on CPU; run_demo.sh: ns-train l3gs + synthetic stream (GPU)"
run_command: docker build -t l3gs:latest --build-arg CUDA_ARCH=8.6 . && docker run --rm -it --gpus all --network=host --name l3gs_demo --shm-size=512m -e ROS_DOMAIN_ID=30 -v l3gs_cache:/root/.cache l3gs:latest run_demo.sh (stop with docker stop l3gs_demo)
result: partial
result_detail: "CPU verification passes (notes); GPU demo run 2026-12-04 on RTX 3090: all 120 synthetic ImagePoses streamed into ns-train l3gs, splat grew from 1.2k to ~441k Gaussians, ~104k steps in ~25 min (5.6-6.3 ms/iter early, ~13 ms later; 108-114 M rays/s early, ~48 M later), 2.6 GB GPU memory, no errors; LERF language features (viewer button) and queries not exercised"
fixes: "GPU run: CLIP download stalls on the Docker bridge (MTU) -> --network=host / prefetch into l3gs_cache; ns-train ignores SIGINT -> docker stop; in-repo lifelong_msgs older than the code -> overlay with legs_ros_ws msgs; pip --no-deps install to avoid gsplat rebuild without torch; scikit-learn undeclared; tinycudann CPU stub; Fast DDS 8 MB SHM profile"
image_size: 16.4 GB
build_minutes: ~75 (first full build on this host, incl. downloads; tiny-cuda-nn + gsplat compile ~20)
work_minutes: GPU part ~60 (mostly build and downloads)
date: "2026-12-04"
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
