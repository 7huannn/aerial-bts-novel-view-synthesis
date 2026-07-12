#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FEATSPLAT_ROOT="${FEATSPLAT_ROOT:-$ROOT/external/FeatSplat}"
DATASET="${DATASET:-$ROOT/outputs/runs/hcm0031_public/phase2_real/public-all-images-aa-lessdown-30k-gate-v1/01_export_colmap_train/dataset}"
OUTPUT="${OUTPUT:-$ROOT/outputs/challengers/featsplat/hcm0031_public/smoke-latent8}"
PYTHON="${PYTHON:-python}"

test -f "$FEATSPLAT_ROOT/featsplat/train.py" || { echo "FeatSplat not found: $FEATSPLAT_ROOT" >&2; exit 2; }
test -d "$DATASET/colmap/sparse/0" || { echo "COLMAP model not found: $DATASET/colmap/sparse/0" >&2; exit 2; }
"$PYTHON" -c 'import torch, gsplat; assert torch.cuda.is_available()' || {
  echo "Python environment needs CUDA PyTorch and gsplat. Create it from configs/featsplat-environment.yml, then set PYTHON=/path/to/env/bin/python." >&2
  exit 2
}

# FeatSplat expects the original COLMAP sparse/0 layout; our exporter nests it under colmap/.
ln -sfn colmap/sparse "$DATASET/sparse"
mkdir -p "$OUTPUT"

cd "$FEATSPLAT_ROOT"
exec "$PYTHON" featsplat/train.py \
  --source_path "$DATASET" \
  --model_path "$OUTPUT" \
  --images images_4 \
  --resolution 1 \
  --data_device cpu \
  --n_latents 8 \
  --pixel_embedding \
  --pos_embedding \
  --iterations 20 \
  --densify_until_iter 0 \
  --test_iterations 999999 \
  --quiet
