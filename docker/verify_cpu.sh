#!/bin/bash
# CPU-only verification (no GPU / no nvidia runtime needed).
#   1. Python stack imports (torch, gsplat, nerfstudio, open_clip, rclpy, lifelong_msgs, cv_bridge)
#   2. compiled CUDA extensions exist (gsplat csrc, tinycudann bindings)
#   3. `ns-train -h` lists the l3gs method (entry point registration)
#   4. lifelong_msgs interfaces match what L3GS_trainer.py reads
#   5. ROS plumbing: demo publisher -> repo's TricamTrainerNode -> decode path
set -eo pipefail
EXPECT=${EXPECT:-20}
RATE=${RATE:-5}

if ! python3 -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  echo "[verify] no CUDA device: masking tinycudann with /opt/L3GS/docker/cpu_stubs"
  export PYTHONPATH=/opt/L3GS/docker/cpu_stubs${PYTHONPATH:+:$PYTHONPATH}
fi

echo "== 1. imports"
python3 - <<'PY'
import importlib, torch
print("torch", torch.__version__, "cuda build", torch.version.cuda, "cuda available", torch.cuda.is_available())
for m in ["torchvision", "gsplat", "nerfstudio", "open_clip", "open3d", "viser", "rclpy", "cv_bridge",
          "message_filters", "sklearn", "lifelong_msgs.msg", "l3gs.L3GS_config"]:
    mod = importlib.import_module(m)
    print(f"  ok  {m:20s} {getattr(mod, '__version__', '')}")
from importlib.metadata import version
for p in ["nerfstudio", "gsplat", "open-clip-torch", "numpy", "Pillow", "tinycudann"]:
    print(f"  pkg {p:20s} {version(p)}")
PY

echo "== 2. compiled CUDA extensions"
python3 - <<'PY'
import glob, os, importlib.util
gs = os.path.dirname(importlib.util.find_spec("gsplat").origin)
print("  gsplat:", sorted(os.path.basename(p) for p in glob.glob(gs + "/csrc*.so")))
import site
tc = [p for d in site.getsitepackages() for p in glob.glob(d + "/tinycudann_bindings/_*_C*.so")]
print("  tinycudann:", [os.path.basename(p) for p in tc])
assert tc and glob.glob(gs + "/csrc*.so"), "missing compiled extensions"
PY

echo "== 3. ns-train registration"
ns-train -h > /tmp/ns-train-help.txt 2>&1 || true
grep -E "l3gs" /tmp/ns-train-help.txt | head -3 || true
if grep -qw l3gs /tmp/ns-train-help.txt; then echo "  l3gs method registered"
else echo "[verify] l3gs NOT listed by ns-train -h"; tail -20 /tmp/ns-train-help.txt; exit 1; fi
python3 -c "from importlib.metadata import entry_points; \
print('  entry point:', [e.value for e in entry_points(group='nerfstudio.method_configs') if e.name == 'l3gs'])"

echo "== 4. message definitions"
ros2 interface show lifelong_msgs/msg/ImagePoses | grep -E "^[a-z]" | tee /tmp/imageposes.txt
for f in "float64\[\] points" "float64\[\] colors" "float64\[\] prev_poses" "bool got_prev_poses"; do
  grep -q "^$f" /tmp/imageposes.txt || { echo "[verify] ImagePoses lacks '$f'"; exit 1; }
done
ros2 interface show lifelong_msgs/msg/ImagePose | grep -E "^sensor_msgs/CompressedImage img"

echo "== 5. ROS plumbing (publisher -> TricamTrainerNode), domain ${ROS_DOMAIN_ID:-0}"
python3 /opt/L3GS/docker/demo/ros_plumbing_check.py --expect "$EXPECT" --timeout 180 > /tmp/check.log 2>&1 &
CHECK=$!
python3 /opt/L3GS/docker/demo/imagepose_publisher.py --rate "$RATE" --num-frames "$EXPECT" --wait-subscribers 120 \
  > /tmp/publisher.log 2>&1 && PRC=0 || PRC=$?
wait $CHECK && RC=0 || RC=$?
head -n 3 /tmp/check.log; echo "  ..."; tail -n 2 /tmp/check.log
grep -E "matched|done:" /tmp/publisher.log || tail -n 5 /tmp/publisher.log
SENT=$(grep -c "sent frame" /tmp/publisher.log || true)
RECV=$(grep -c "^\[check\] msg " /tmp/check.log || true)
echo "  sent=$SENT received=$RECV expected=$EXPECT (publisher rc=$PRC, check rc=$RC)"
if [ "$RC" -eq 0 ] && [ "$PRC" -eq 0 ] && [ "$SENT" -eq "$EXPECT" ] && [ "$RECV" -eq "$SENT" ]; then
  echo "[verify] ALL CPU CHECKS PASSED"
else
  echo "[verify] plumbing check FAILED"; exit 1
fi
