# syntax=docker/dockerfile:1
# =============================================================================
# L3GS / LEGS  --  ROS 2 Humble + nerfstudio 1.1.1 + gsplat 1.0.0 + CUDA 11.8
# =============================================================================
# Stack (from README.md, l3gs/pyproject.toml and the companion ROS 2 workspace
# https://github.com/BerkeleyAutomation/legs_ros_ws):
#   Ubuntu 22.04, ROS 2 Humble, Python 3.10, CUDA 11.8,
#   torch 2.0.1+cu118 / torchvision 0.15.2+cu118, tiny-cuda-nn (torch bindings),
#   nerfstudio==1.1.1, gsplat@3a18458 (v1.0.0), open-clip-torch==2.23.0.
# lifelong_msgs is built from this repo, but with the msg files replaced by
# docker/lifelong_msgs_overlay/ (the legs_ros_ws versions the trainer actually
# reads: CompressedImage img + points/colors/prev_poses/got_prev_poses).
#
# CUDA kernels (gsplat, tiny-cuda-nn) are compiled at build time WITHOUT a GPU
# for the architectures in CUDA_ARCH (default 8.6 = RTX 30xx/A6000; sm_86
# binaries also run on 8.9 (RTX 40xx/L40)). The LEGS README asks for a GPU with
# >= 20 GB. Examples: A100 -> 8.0, H100 -> 9.0, several -> "8.0;8.6;8.9".
#
# BUILD (from the repo root; tiny-cuda-nn + gsplat CUDA compilation dominate):
#   docker build -t l3gs:latest .
#   docker build -t l3gs:latest --build-arg CUDA_ARCH="8.0;8.6" --build-arg MAX_JOBS=8 .
#   If git/pip TLS handshakes time out inside the build (host uplink MTU < 1500,
#   e.g. a ppp/VPN link, while docker0 uses 1500), build with --network=host.
#
# RUN on a GPU host (needs the NVIDIA driver + nvidia-container-toolkit):
#   # full demo: ns-train l3gs + synthetic ImagePoses stream, viewer on :7007
#   docker run --rm -it --gpus all --name l3gs_demo -p 7007:7007 --shm-size=512m \
#       -e ROS_DOMAIN_ID=30 -v l3gs_cache:/root/.cache l3gs:latest run_demo.sh
#   # stream a nerfstudio dataset instead (e.g. `ns-download-data nerfstudio
#   # --capture-name poster --save-dir /data` run once inside the container)
#   docker run --rm -it --gpus all --name l3gs_demo -p 7007:7007 --shm-size=512m -e ROS_DOMAIN_ID=30 \
#       -v l3gs_cache:/root/.cache -v /path/to/data:/data -e DEMO_DATA=/data/nerfstudio/poster \
#       l3gs:latest run_demo.sh
#   # real robot / bag: run only the trainer and publish ImagePoses on
#   # /camera/color/imagepose from legs_ros_ws (DROID-SLAM node) or `ros2 bag play`
#   docker run --rm -it --gpus all --name l3gs_train --net=host --ipc=host -e ROS_DOMAIN_ID=<id> \
#       -v l3gs_cache:/root/.cache l3gs:latest ns-train l3gs
#   Open http://localhost:7007 (or the viewer.nerf.studio link printed by ns-train).
#   CLIP weights (ViT-B-16 laion2b, ~600 MB) are downloaded on first start into
#   /root/.cache -- keep the named volume to avoid re-downloading.
#
# REAL DATA + LANGUAGE QUERIES (docker/lerf_eval/): stream a COLMAP scene of the
# lerf_ovs set (LangSplat release of the LERF scenes, with box labels; Google
# Drive file 1QF1Po5p5DwTjFHu6tnTeYs_G0egMVmHt, 745 MB) into ns-train l3gs with
# per-frame COLMAP points, train with "Train LERF" on from the start, and after
# 30k steps query every labelled object: hit if the relevancy argmax pixel lies
# in its GT box (LERF/LangSplat localization metric). ~85 min on an RTX 3080 Laptop.
#   docker run --rm --gpus all --network=host --shm-size=2g --name l3gs_lerf -e ROS_DOMAIN_ID=30 \
#       -v l3gs_cache:/root/.cache -v <data>/lerf_ovs:/data/lerf_ovs:ro -v <out>:/out \
#       -e SCENE=/data/lerf_ovs/teatime -e LABELS=/data/lerf_ovs/label/teatime \
#       -e STREAM=/out/teatime_stream -e OUT=/out/eval_teatime \
#       l3gs:latest /opt/L3GS/docker/lerf_eval/run_lerf_eval.sh
#   -> per-query HIT/miss lines, "[eval] ... localization 51/59 = 86.4%", eval.json, renders.
#
# RUN on a CPU-only host (verifies imports, compiled extensions, method
# registration, message package and the ROS 2 data path into TricamTrainerNode):
#   docker run --rm --name l3gs_verify --shm-size=512m -e ROS_DOMAIN_ID=31 l3gs:latest verify_cpu.sh
#   # just the publisher, e.g. to feed a trainer elsewhere on the network:
#   docker run --rm --name l3gs_pub --shm-size=512m -e ROS_DOMAIN_ID=31 l3gs:latest \
#       python3 /opt/L3GS/docker/demo/imagepose_publisher.py --loop --wait-subscribers 0
#
# Fast DDS uses docker/fastdds_shm.xml (SHM 8 MB + UDPv4) inside the container;
# to talk to other hosts unset it: -e FASTRTPS_DEFAULT_PROFILES_FILE=
# =============================================================================
ARG CUDA_IMAGE=nvidia/cuda:11.8.0-devel-ubuntu22.04
FROM ${CUDA_IMAGE}

ARG CUDA_ARCH="8.6"
ARG MAX_JOBS=4
ARG TCNN_COMMIT=4892659e015b12bd2fce446b8a8e33e646b21746
ARG GSPLAT_COMMIT=3a184580a0509da80d8d7a56178ab5c6bb736575

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 LC_ALL=C.UTF-8 TZ=Etc/UTC \
    PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1

# ---- system packages + ROS 2 Humble (ros-base; cv_bridge, message_filters, rosbag2)
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl gnupg2 lsb-release software-properties-common locales \
    && add-apt-repository -y universe \
    && curl -sSL --retry 5 --retry-all-errors --connect-timeout 30 https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
         -o /usr/share/keyrings/ros-archive-keyring.gpg \
    && echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main" \
         > /etc/apt/sources.list.d/ros2.list \
    && apt-get update && apt-get install -y --no-install-recommends \
        git build-essential cmake ninja-build pkg-config \
        python3-dev python3-pip python3-colcon-common-extensions \
        libgl1 libegl1 libglib2.0-0 libgomp1 libsm6 libxext6 libxrender1 libusb-1.0-0 ffmpeg \
        ros-humble-ros-base ros-humble-cv-bridge ros-humble-message-filters \
        ros-humble-rosbag2 ros-humble-rmw-fastrtps-cpp \
        ros-humble-sensor-msgs ros-humble-geometry-msgs ros-humble-rosidl-default-generators \
    && rm -rf /var/lib/apt/lists/*

# ---- lifelong_msgs (ament_cmake message package) -> /opt/ros_ws
COPY lifelong_msgs /opt/ros_ws/src/lifelong_msgs
COPY docker/lifelong_msgs_overlay/msg/ /opt/ros_ws/src/lifelong_msgs/msg/
RUN . /opt/ros/humble/setup.sh && cd /opt/ros_ws \
    && colcon build --event-handlers console_direct- \
    && rm -rf build log

# ---- PyTorch (README: torch 2.0.1+cu118, no conda when using ROS)
# Old Ubuntu pip breaks some pyproject builds -> upgrade first. setuptools<70
# per legs_ros_ws README (pkg_resources.packaging import in torch 2.0 cpp_extension).
RUN python3 -m pip install --upgrade pip "setuptools==69.5.1" wheel \
    && python3 -m pip install torch==2.0.1+cu118 torchvision==0.15.2+cu118 \
         --extra-index-url https://download.pytorch.org/whl/cu118

# ---- CUDA extensions, compiled without a GPU for CUDA_ARCH
ENV TORCH_CUDA_ARCH_LIST=${CUDA_ARCH} \
    FORCE_CUDA=1 \
    MAX_JOBS=${MAX_JOBS} \
    PIP_DEFAULT_TIMEOUT=60 PIP_RETRIES=10
# tiny-cuda-nn: clone (with submodules) in a retry loop, because a flaky network
# otherwise kills the build, then compile from the local checkout once.
RUN export TCNN_CUDA_ARCHITECTURES=$(echo "${CUDA_ARCH}" | tr -d '.' | tr ' ' ';') \
    && python3 -m pip install ninja \
    && for i in 1 2 3 4 5; do \
         rm -rf /tmp/tcnn; \
         git clone --quiet https://github.com/NVlabs/tiny-cuda-nn /tmp/tcnn \
         && git -C /tmp/tcnn checkout --quiet ${TCNN_COMMIT} \
         && git -C /tmp/tcnn submodule update --init --recursive --quiet && break; \
         [ $i = 5 ] && exit 1; sleep 20; \
       done \
    && python3 -m pip install --no-build-isolation /tmp/tcnn/bindings/torch \
    && rm -rf /tmp/tcnn
# gsplat: the commit pinned in l3gs/pyproject.toml (v1.0.0), built against the torch above.
RUN for i in 1 2 3; do \
         python3 -m pip install --no-build-isolation \
           "gsplat@git+https://github.com/nerfstudio-project/gsplat@${GSPLAT_COMMIT}" && break; \
         [ $i = 3 ] && exit 1; sleep 20; \
       done

# ---- l3gs (nerfstudio method plugin, editable like the README's `pip install -e .`)
COPY l3gs/pyproject.toml l3gs/MANIFEST.in /opt/L3GS/l3gs/
COPY l3gs/l3gs /opt/L3GS/l3gs/l3gs
# pip does not accept the pre-built gsplat for l3gs's `gsplat@git+...` direct-URL
# requirement and would rebuild it in an isolated env without torch (fails). So
# install l3gs with --no-deps and its declared deps (l3gs/pyproject.toml) explicitly;
# nerfstudio 1.1.1 itself pins gsplat==1.0.0, which the wheel above satisfies.
# scikit-learn: imported lazily by ll_gaussian_splatting.k_nearest_sklearn but not declared.
# apt (ROS) installs some Python packages distutils-style, which pip cannot
# uninstall ("Cannot uninstall blinker 1.4"): shadow those in /usr/local first.
RUN python3 -m pip install --ignore-installed blinker PyYAML psutil cryptography pyparsing \
         attrs appdirs decorator docutils lark python-dateutil "numpy==1.26.2" "Pillow==10.3.0" \
         matplotlib scipy cycler fonttools kiwisolver \
    && python3 -m pip install --no-deps -e /opt/L3GS/l3gs \
    && (python3 -m pip install "nerfstudio==1.1.1" "Pillow>=9.3.0,<=10.3.0" "urllib3==1.26.15" \
          "open-clip-torch==2.23.0" "numpy==1.26.2" scikit-learn \
        || (sleep 20 && python3 -m pip install "nerfstudio==1.1.1" "Pillow>=9.3.0,<=10.3.0" \
          "urllib3==1.26.15" "open-clip-torch==2.23.0" "numpy==1.26.2" scikit-learn)) \
    && python3 -c "import torch, importlib.metadata as m; \
assert torch.__version__.startswith('2.0.1'), torch.__version__; \
assert m.version('gsplat') == '1.0.0', m.version('gsplat'); print('torch', torch.__version__, 'gsplat', m.version('gsplat'))"
COPY . /opt/L3GS

ENV FASTRTPS_DEFAULT_PROFILES_FILE=/opt/L3GS/docker/fastdds_shm.xml \
    RMW_IMPLEMENTATION=rmw_fastrtps_cpp \
    PATH=/opt/L3GS/docker:${PATH}
RUN echo "source /opt/ros/humble/setup.bash && source /opt/ros_ws/install/setup.bash" >> /root/.bashrc
WORKDIR /opt/L3GS/l3gs
EXPOSE 7007
ENTRYPOINT ["/opt/L3GS/docker/entrypoint.sh"]
CMD ["bash"]
