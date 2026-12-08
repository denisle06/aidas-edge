#!/usr/bin/env bash
# One-shot eye-state pipeline: download -> prep -> train -> export -> sweep_val -> evaluate -> eval_threshold.
# Run from anywhere; paths below are relative to the repo root unless you override them.
#   PY         python interpreter          (default: python)
#   DATA       dataset folder              (default: scripts/eyestate/data)
#   OUT        output folder               (default: scripts/eyestate/out)
#   YUNET      YuNet face detector ONNX    (default: models/face_detector/face_detection_yunet_2023mar.onnx)
#   OLD        old face classifier ONNX    (default: models/drowsiness_2stage/drowsiness_efficientnet_b0.onnx)
#   EPOCHS     training epochs             (default: 25)
#   THRESHOLD  eye-closed threshold for the final test score (default: 0.70)
set -euo pipefail
cd "$(dirname "$0")/../.."
S=scripts/eyestate
PY=${PY:-python}
DATA=${DATA:-$S/data}
OUT=${OUT:-$S/out}
YUNET=${YUNET:-models/face_detector/face_detection_yunet_2023mar.onnx}
OLD=${OLD:-models/drowsiness_2stage/drowsiness_efficientnet_b0.onnx}
EPOCHS=${EPOCHS:-25}
THRESHOLD=${THRESHOLD:-0.70}
mkdir -p "$OUT"
exec > >(tee -a "$OUT/run_all.log") 2>&1

echo "== download $(date)"
for i in 1 2 3; do
  $PY -I $S/download.py "$DATA" && break || echo "download retry $i"
done
echo "== prep $(date)";      $PY -I $S/prep.py "$DATA" "$OUT" "$YUNET"
echo "== train $(date)";     $PY -I $S/train.py "$OUT" "$EPOCHS"
echo "== export $(date)";    $PY -I $S/export.py "$OUT"
echo "== sweep_val $(date)"; $PY -I $S/sweep_val.py "$OUT" "$OLD" "$YUNET"
echo "== evaluate $(date)";  $PY -I $S/evaluate.py "$OUT" "$OLD" "$YUNET"
echo "== test @ $THRESHOLD $(date)"; $PY -I $S/eval_threshold.py "$OUT" "$OLD" "$YUNET" "$THRESHOLD"
echo "== ALL DONE $(date)"
