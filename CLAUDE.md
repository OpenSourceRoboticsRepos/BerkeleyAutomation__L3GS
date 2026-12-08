# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Code for the IROS 2024 paper "Language-Embedded Gaussian Splats (LEGS)". `l3gs/` is a nerfstudio method plugin that builds a Gaussian splat plus a CLIP language field **incrementally from a live ROS 2 stream** of posed images (no dataset on disk). `lifelong_msgs/` is the ROS 2 (ament_cmake, Humble) message package for that stream. The robot side (cameras, DROID-SLAM, which produce the stream) lives in the companion repo https://github.com/BerkeleyAutomation/legs_ros_ws. That repo is not included here.

There are no tests, no linter config and no CI. Nothing in this repo is a ROS package except `lifelong_msgs`.

## Install and run (from README.md)

```bash
# deps (README: no conda if you use ROS; ROS 2 + conda don't mix)
pip install torch==2.0.1+cu118 torchvision==0.15.2+cu118 --extra-index-url https://download.pytorch.org/whl/cu118
pip install ninja git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch
cd l3gs && python -m pip install -e . && ns-install-cli   # pulls nerfstudio==1.1.1, gsplat@3a18458 (1.0.0)

# message package: build it in a ROS 2 Humble colcon workspace, then
source ~/ros2_ws/install/setup.bash                       # l3gs/launch_instructions.txt
ns-train -h                                               # method is listed as "l3gs"
ns-train l3gs                                             # then publish/play ImagePoses (below)
```
The README says the subcommands are "lllegos and llgs", but the only entry point in `l3gs/pyproject.toml` is `l3gs` (`l3gs.L3GS_config:l3gs_method`). Training waits for ROS messages. The viewer runs on port 7007; forward that port. "Train LERF" (language features) and "Start Differencing" are viewer buttons, and queries are typed into the "LERF Positives" text box.

## Architecture

**Method registration.** `l3gs/l3gs/L3GS_config.py` builds a `MethodSpecification` whose `TrainerConfig` is the repo's own `l3gs/L3GS_trainer.py:TrainerConfig`. Its `_target` is the custom `Trainer`, so `ns-train l3gs` runs this repo's training loop, not nerfstudio's. Pipeline `L3GSPipeline` -> datamanager `L3GSDataManager[L3GSDataset]` -> dataparser `L3GSDataParser` -> model `LLGaussianSplattingModel` (extends nerfstudio splatfacto, renders with gsplat 1.0 `rasterization`, and imports `gsplat.cuda_legacy`) -> `GaussianLERFField` (tiny-cuda-nn hash grid + MLP for CLIP features). The image encoder is OpenCLIP ViT-B-16 `laion2b_s34b_b88k`, hard-coded to `cuda:0`. `*_old.py`, `*2.py` and `clip_test.py` are stale variants that nothing imports.

**ROS -> training data path** (`L3GS_trainer.py`):
1. `Trainer.train()` calls `rclpy.init()`. Because `Trainer.multicam = True`, it creates `TricamTrainerNode`, which subscribes to `lifelong_msgs/ImagePoses` on `/camera/color/imagepose` and publishes the localized query position as `geometry_msgs/Vector3` on `/gsplat/coord`. `TrainerNode` (single `ImagePose`) is the non-multicam path. The loop calls `rclpy.spin_once(timeout_sec=0)` inside the training `while True`.
2. The callback queues `(image_poses[0], points, colors, None, got_prev_poses, cam_lr=0)`. If `got_prev_poses` is true, it instead queues `prev_poses` (N x 7 bundle-adjusted poses `x y z qx qy qz qw`), which `L3GS_dataset.add_BA_poses` -> `Trainer.update_poses` applies to existing cameras.
3. `process_image` decodes `img` with `CvBridge.compressed_imgmsg_to_cv2(..., 'rgb8')` (it must be a **CompressedImage**) and `depth` as `16UC1` in mm. It converts the pose with `ros_pose_to_nerfstudio` (quaternion + position -> 3x4 c2w used as-is, nerfstudio/OpenGL convention) and builds a `Cameras` with intrinsics divided by `image_downscale_factor` (4). Then `L3GSDataManager.process_image` anti-alias-downsamples the image and `L3GSDataset.add_image` writes it into preallocated tensors (`num_images=1000`, overflow asserts).
4. `points`/`colors` (a flat DROID-SLAM point cloud in the **first camera's OpenCV frame**) are deprojected by `deproject_droidslam_point_cloud` and fed to the model as new Gaussians. The model starts from 15 random Gaussians (`num_random`).
5. Training starts after 5 poses arrive. A one-time `auto_orient_and_center_poses` sets the dataparser transform (scale fixed to 1, metric). CLIP pyramid features run in a separate `mp.Process` (`PyramidEmbeddingDataloader`, spawn start method), and only after "Train LERF" is clicked.

`L3GS_dataset.py` hard-codes the extrinsics of the LEGS rig (ZED left, RealSense D455, ZED right; `cam_0_to_1`, ...), and `L3GSDataParserConfig` defaults to 848x480 images. `handle_stage_btn`, `handle_start_droidslam` and the `generate_pseudo_labels.py`/`sample_training_images_for_gpt.py` scripts use absolute paths from the authors' machines (`/home/lerf/...`, `/home/lifelong/...`).

**Message definitions: important mismatch.** `lifelong_msgs/msg/` in this repo is older than the code: `ImagePose.img` is `sensor_msgs/Image` and `ImagePoses` has only `image_poses`. The trainer reads `msg.points`, `msg.colors`, `msg.prev_poses`, `msg.got_prev_poses` (`TricamTrainerNode.add_img_callback`) and decodes `img` with `compressed_imgmsg_to_cv2`, so it needs the legs_ros_ws versions (`img: sensor_msgs/CompressedImage`; `ImagePoses` adds `float64[] points, float64[] colors, int64[] mask_idxs, float64[] prev_poses, bool got_prev_poses`). `docker/lifelong_msgs_overlay/msg/` holds verbatim copies of legs_ros_ws `lifelong_msgs/msg/*.msg` (checked against GitHub). Build those (or legs_ros_ws's `lifelong_msgs`), not the in-repo ones, or `ns-train l3gs` fails on the first message.

## Docker

`Dockerfile` (usage in its header): CUDA 11.8 devel + ROS 2 Humble + torch 2.0.1+cu118 + tiny-cuda-nn + gsplat 1.0.0 + `pip install --no-deps -e l3gs` followed by its declared deps (pip would otherwise rebuild the `gsplat@git+` requirement in an isolated env without torch) + scikit-learn (used but undeclared). `lifelong_msgs` is built in `/opt/ros_ws` with the overlay msgs; `docker/entrypoint.sh` sources both setups. CUDA kernels are compiled without a GPU for `--build-arg CUDA_ARCH` (default `8.6`).

```bash
docker build -t l3gs:latest .                     # add --build-arg CUDA_ARCH="8.0;8.6" for other GPUs
                                                  # add --network=host if TLS times out (host MTU < 1500)
# CPU-only host (verified): imports, compiled extensions, ns-train registration, msgs, ROS plumbing
docker run --rm --name l3gs_verify --shm-size=512m -e ROS_DOMAIN_ID=31 l3gs:latest verify_cpu.sh
# GPU host (verified 2026-12-04 on an RTX 3090: 120 synthetic frames, ~441k Gaussians, ~100k steps in ~25 min)
docker run --rm -it --gpus all --network=host --name l3gs_demo --shm-size=512m -e ROS_DOMAIN_ID=30 \
    -v l3gs_cache:/root/.cache l3gs:latest run_demo.sh
docker stop l3gs_demo   # ns-train ignores SIGINT/Ctrl-C while spinning ROS; stop the container instead
```
- On hosts whose uplink MTU is < 1500 the first-start CLIP download (Hugging Face, ~600 MB) stalls on the Docker bridge network: use `--network=host` (viewer then on host port 7007), or prefetch once with `open_clip.create_model_and_transforms('ViT-B-16', pretrained='laion2b_s34b_b88k')` into the `l3gs_cache` volume.
- `run_demo.sh` starts `ns-train l3gs` plus `demo/imagepose_publisher.py`, which streams a ray-cast synthetic scene (exact poses, depth and a DROID-SLAM-style point cloud) or a nerfstudio dataset via `DEMO_DATA=/data/...`. The publisher waits for a subscriber, then 1 s, before sending.
- `verify_cpu.sh` runs `demo/ros_plumbing_check.py`: the repo's own `TricamTrainerNode` with a stub trainer, decoding every message as `process_image` does and deprojecting points with `Trainer.deproject_droidslam_point_cloud` on CPU. It passes only if sent == received == `EXPECT` (default 20). On CPU it masks tinycudann with `docker/cpu_stubs`, because the real module raises `EnvironmentError` (not `ImportError`) at import when there is no GPU.
- `fastdds_shm.xml` is the default Fast DDS profile (8 MB SHM + UDPv4); ~1 MB ImagePoses messages are otherwise silently dropped. Give containers `--shm-size` >= 256m.

Use a distinct `-e ROS_DOMAIN_ID` per container group, and name containers `l3gs_*` with `--rm`.
