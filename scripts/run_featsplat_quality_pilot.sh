#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -z "${PROJECT_HARNESS_SCRATCH:-}" ]]; then
  exec python "$ROOT/scripts/project_harness.py" run EXP-020 -- bash "$0" "$@"
fi
PYTHON="${PYTHON:-$HOME/miniconda3/envs/featsplat/bin/python}"
FEATSPLAT_ROOT="${FEATSPLAT_ROOT:-$ROOT/external/FeatSplat}"
DATASET="${DATASET:-$ROOT/outputs/runs/hcm0031_public/phase2_real/public-all-images-aa-lessdown-30k-gate-v1/01_export_colmap_train/dataset}"
MANIFEST="${MANIFEST:-$ROOT/outputs/processed/hcm0031_public/manifest.json}"
OUTPUT="${OUTPUT:-$ROOT/outputs/challengers/featsplat/hcm0031_public/pilot-latent8-native-15k}"
RENDERS="${RENDERS:-$ROOT/outputs/challengers/featsplat/hcm0031_public/pilot-latent8-native-15k-eval/renders}"

cd "$ROOT"
python scripts/project_harness.py gate EXP-020
test ! -e "$OUTPUT" || { echo "Refusing to overwrite existing pilot: $OUTPUT" >&2; exit 2; }
"$PYTHON" -c 'import torch, gsplat; assert torch.cuda.is_available()'
ln -sfn colmap/sparse "$DATASET/sparse"
mkdir -p "$OUTPUT"

nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader,nounits --loop-ms=1000 > "$OUTPUT/vram_mib.csv" &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true' EXIT

cd "$FEATSPLAT_ROOT"
"$PYTHON" featsplat/train.py \
  --source_path "$DATASET" \
  --model_path "$OUTPUT" \
  --images images \
  --resolution 1 \
  --data_device cpu \
  --n_latents 8 \
  --pixel_embedding \
  --pos_embedding \
  --iterations 15000 \
  --densify_until_iter 7500 \
  --test_iterations 999999 \
  --quiet 2>&1 | tee "$OUTPUT/train.log"

cd "$ROOT"
"$PYTHON" scripts/render_featsplat_targets.py \
  --manifest "$MANIFEST" \
  --model "$OUTPUT" \
  --output "$RENDERS" \
  --featsplat-root "$FEATSPLAT_ROOT" \
  --iteration 15000
