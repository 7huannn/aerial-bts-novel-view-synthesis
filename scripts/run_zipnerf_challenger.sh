#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY_ENV="${PY_ENV:-/home/thuan/miniconda3/envs/py311}"
DATASET="${DATASET:-$ROOT/outputs/runs/hcm0031_public/phase2_real/public-all-images-aa-lessdown-30k-gate-v1/01_export_colmap_train/dataset}"
MAX_ITERS="${MAX_ITERS:-25000}"
RUN_NAME="${RUN_NAME:-fullres-25k-v1}"

export PYTHONPATH="$ROOT/external/zipnerf-pytorch/extensions/cuda:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$PY_ENV/lib/python3.11/site-packages/torch/lib:$PY_ENV/lib/python3.11/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}"
export TF_CPP_MIN_LOG_LEVEL=3

exec "$PY_ENV/bin/ns-train" zipnerf \
  --output-dir "$ROOT/outputs/challengers/zipnerf" \
  --experiment-name hcm0031_public \
  --timestamp "$RUN_NAME" \
  --max-num-iterations "$MAX_ITERS" \
  --steps-per-save 5000 \
  --steps-per-eval-batch 100000 \
  --steps-per-eval-image 100000 \
  --vis tensorboard \
  --pipeline.datamanager.train-num-rays-per-batch 4096 \
  --pipeline.datamanager.eval-num-rays-per-batch 2048 \
  --pipeline.model.eval-num-rays-per-chunk 2048 \
  colmap \
  --data "$DATASET" \
  --images-path images \
  --colmap-path colmap/sparse/0 \
  --downscale-factor 1 \
  --orientation-method none \
  --center-method none \
  --auto-scale-poses False \
  --assume-colmap-world-coordinate-convention False \
  --eval-mode all \
  --load-3D-points False
