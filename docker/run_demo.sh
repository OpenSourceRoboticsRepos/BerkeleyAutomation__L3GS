#!/bin/bash
# GPU demo: start `ns-train l3gs` (ROS 2 subscriber + viewer on :7007) and stream
# ImagePoses into it from docker/demo/imagepose_publisher.py.
#   DEMO_DATA=/data/poster  -> stream a nerfstudio dataset instead of the synthetic scene
#   PUB_ARGS="..."          -> extra publisher args (e.g. "--rate 1 --loop")
#   NS_ARGS="..."           -> extra ns-train args
# Language features: after a few hundred steps click "Train LERF" in the viewer,
# then type a query in the viewer's text box.
set -e
cd /opt/L3GS/l3gs
if ! python3 -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  echo "ERROR: no CUDA device visible. Run with 'docker run --gpus all ...' on an NVIDIA host." >&2
  echo "       For the CPU-only ROS plumbing check use: verify_cpu.sh" >&2
  exit 1
fi
PUB=(python3 /opt/L3GS/docker/demo/imagepose_publisher.py --wait-subscribers 600)
[ -n "$DEMO_DATA" ] && PUB+=(--data "$DEMO_DATA" --downscale 2)
# shellcheck disable=SC2206
PUB+=($PUB_ARGS)
"${PUB[@]}" &
PUB_PID=$!
trap 'kill $PUB_PID 2>/dev/null || true' EXIT
# shellcheck disable=SC2086
ns-train l3gs --viewer.websocket-host 0.0.0.0 --viewer.websocket-port 7007 $NS_ARGS
