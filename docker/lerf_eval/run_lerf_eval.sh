#!/bin/bash
# Real-data LEGS run + open-vocabulary localization on a lerf_ovs scene.
#   SCENE=/data/lerf_ovs/teatime LABELS=/data/lerf_ovs/label/teatime STREAM=/out/stream OUT=/out/eval
#   SCALE=0.12 (COLMAP units -> ~metres), MIN_STEPS / SETTLE_STEPS: see train_and_query.py
set -e
: "${SCENE:?}" "${LABELS:?}" "${STREAM:?}" "${OUT:?}"
D=/opt/L3GS/docker
python3 $D/lerf_eval/colmap_to_stream.py "$SCENE" "$STREAM" --scale "${SCALE:-0.12}"
read -r N IMG_W IMG_H < <(python3 -c "import json,sys; f=json.load(open(sys.argv[1]))['frames']; print(len(f), f[0]['w'], f[0]['h'])" "$STREAM/transforms.json")
export IMG_W IMG_H
python3 $D/demo/imagepose_publisher.py --data "$STREAM" --wait-subscribers 900 --rate "${RATE:-2}" &
PUB=$!
trap 'kill $PUB 2>/dev/null || true' EXIT
cd /opt/L3GS/l3gs
STREAM_JSON="$STREAM/transforms.json" LABEL_DIR="$LABELS" OUT_DIR="$OUT" STREAM_FRAMES="$N" \
  python3 $D/lerf_eval/train_and_query.py --viewer.websocket-host 127.0.0.1 --viewer.websocket-port 7007 $NS_ARGS
