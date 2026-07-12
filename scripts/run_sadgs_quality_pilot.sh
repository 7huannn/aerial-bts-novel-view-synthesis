#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -z "${PROJECT_HARNESS_SCRATCH:-}" ]]; then
  exec python "$ROOT/scripts/project_harness.py" run EXP-022 -- bash "$0" "$@"
fi
PYTHON="${PYTHON:-$HOME/miniconda3/envs/sadgs/bin/python}"
SADGS_ROOT="${SADGS_ROOT:-$ROOT/external/SADGS}"
SOURCE_DATASET="${SOURCE_DATASET:-$ROOT/outputs/runs/hcm0031_public/phase2_real/public-all-images-aa-lessdown-30k-gate-v1/01_export_colmap_train/dataset}"
MANIFEST="${MANIFEST:-$ROOT/outputs/processed/hcm0031_public/manifest.json}"
BASELINE="${BASELINE:-$ROOT/outputs/evaluation/hcm0031_public/fregs_gate/baseline.json}"
BASELINE_RENDERS="${BASELINE_RENDERS:-$ROOT/outputs/runs/hcm0031_public/phase2_real/public-all-images-aa-lessdown-30k-gate-v1/03_render_eval/renders/target}"
RUN_ROOT="${RUN_ROOT:-$ROOT/outputs/challengers/sadgs/hcm0031_public/exp022-outdoor-3k}"
DATASET="$RUN_ROOT/dataset"
MODEL="$RUN_ROOT/model"
RENDERS="$RUN_ROOT/renders"
EVAL_ROOT="$ROOT/outputs/evaluation/hcm0031_public/sadgs_gate"
PIN="029814fb5ed773e4a794cec5115951a64f610ab8"

cd "$ROOT"
python scripts/project_harness.py gate EXP-022
test -x "$PYTHON" || { echo "Missing SAD-GS Python: $PYTHON" >&2; exit 2; }
test -d "$SADGS_ROOT/.git" || { echo "Missing SAD-GS checkout: $SADGS_ROOT" >&2; exit 2; }
test "$(git -C "$SADGS_ROOT" rev-parse HEAD)" = "$PIN" || { echo "SAD-GS checkout is not pinned to $PIN" >&2; exit 2; }
"$PYTHON" -c 'import torch; assert torch.cuda.is_available(); import diff_gaussian_rasterization_structgs, simple_knn, fused_ssim'
test ! -e "$RUN_ROOT" || { echo "Refusing to overwrite existing EXP-022 run: $RUN_ROOT" >&2; exit 2; }
test ! -e "$EVAL_ROOT" || { echo "Refusing to overwrite existing EXP-022 evaluation: $EVAL_ROOT" >&2; exit 2; }

mkdir -p "$DATASET" "$MODEL"
ln -s "$SOURCE_DATASET/images" "$DATASET/images"
ln -s "$SOURCE_DATASET/colmap/sparse" "$DATASET/sparse"
git -C "$SADGS_ROOT" rev-parse HEAD > "$RUN_ROOT/sadgs_commit.txt"
"$PYTHON" -m pip freeze > "$RUN_ROOT/pip_freeze.txt"
nvidia-smi -q > "$RUN_ROOT/gpu_info.txt"
date --iso-8601=seconds > "$RUN_ROOT/started_at.txt"

nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader,nounits --loop-ms=1000 > "$RUN_ROOT/vram_mib.csv" &
monitor_pid=$!
trap 'status=$?; kill "$monitor_pid" 2>/dev/null || true; date --iso-8601=seconds > "$RUN_ROOT/finished_at.txt"; echo "$status" > "$RUN_ROOT/exit_code.txt"' EXIT

cd "$SADGS_ROOT"
"$PYTHON" train.py \
  -s "$DATASET" -m "$MODEL" -i images \
  --optimizer_type hybrid \
  --split_ratio_threshold 0.4 \
  --sample_bbox_faces \
  --warmup_densification \
  --mult 0.25 \
  --iterations 3000 \
  --position_lr_max_steps 3000 \
  --opacity_reset_interval 1200 \
  --densification_interval 500 \
  --densify_until_iter 1900 \
  --densify_from_iter 100 \
  --save_iterations 3000 \
  --prune_iterations 1900 \
  --quiet 2>&1 | tee "$RUN_ROOT/train.log"

cd "$ROOT"
"$PYTHON" scripts/render_sadgs_targets.py \
  --manifest "$MANIFEST" \
  --model "$MODEL" \
  --output "$RENDERS" \
  --sadgs-root "$SADGS_ROOT" \
  --iteration 3000 \
  --mult 0.25 2>&1 | tee "$RUN_ROOT/render.log"

mkdir -p "$EVAL_ROOT"
PYTHONPATH=src "$PYTHON" scripts/eval_sadgs_gate.py \
  --manifest "$MANIFEST" \
  --renders "$RENDERS" \
  --baseline-renders "$BASELINE_RENDERS" \
  --baseline "$BASELINE" \
  --output "$EVAL_ROOT/gate_result.json" 2>&1 | tee "$EVAL_ROOT/eval.log"
