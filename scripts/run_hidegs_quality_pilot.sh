#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -z "${PROJECT_HARNESS_SCRATCH:-}" ]]; then
  exec python "$ROOT/scripts/project_harness.py" run EXP-024 -- bash "$0" "$@"
fi
PYTHON="${PYTHON:-$HOME/miniconda3/envs/hidegs/bin/python}"
HIDEGS_ROOT="${HIDEGS_ROOT:-$ROOT/external/HiDeGS}"
SOURCE_DATASET="${SOURCE_DATASET:-$ROOT/outputs/runs/hcm0031_public/phase2_real/public-all-images-aa-lessdown-30k-gate-v1/01_export_colmap_train/dataset}"
MANIFEST="${MANIFEST:-$ROOT/outputs/processed/hcm0031_public/manifest.json}"
BASELINE="${BASELINE:-$ROOT/outputs/evaluation/hcm0031_public/fregs_gate/baseline.json}"
BASELINE_RENDERS="${BASELINE_RENDERS:-$ROOT/outputs/runs/hcm0031_public/phase2_real/public-all-images-aa-lessdown-30k-gate-v1/03_render_eval/renders/target}"
DEPTH_WEIGHTS="${DEPTH_WEIGHTS:-$HIDEGS_ROOT/submodules/Depth-Anything-V2/checkpoints/depth_anything_v2_vitl.pth}"
RUN_ROOT="${RUN_ROOT:-$ROOT/outputs/challengers/hidegs/hcm0031_public/exp024-uav-3k}"
PREPARED_DATASET="${PREPARED_DATASET:-}"
to_root_path() {
  case "$1" in
    /*) printf '%s\n' "$1" ;;
    *) printf '%s/%s\n' "$ROOT" "$1" ;;
  esac
}
RUN_ROOT="$(to_root_path "$RUN_ROOT")"
if [[ -n "$PREPARED_DATASET" ]]; then
  PREPARED_DATASET="$(to_root_path "$PREPARED_DATASET")"
fi
DATASET="${PREPARED_DATASET:-$RUN_ROOT/dataset}"
MODEL="$RUN_ROOT/model"
DEPTHS="$DATASET/depths"
RENDERS="$RUN_ROOT/renders"
EVAL_ROOT="${EVAL_ROOT:-$ROOT/outputs/evaluation/hcm0031_public/hidegs_gate}"
EVAL_ROOT="$(to_root_path "$EVAL_ROOT")"
PIN="2fca02144b576e41afbf7a1dd5de35554e936d66"

cd "$ROOT"
python scripts/project_harness.py gate EXP-024
test -x "$PYTHON" || { echo "Missing HiDeGS Python: $PYTHON" >&2; exit 2; }
test -d "$HIDEGS_ROOT/.git" || { echo "Missing HiDeGS checkout: $HIDEGS_ROOT" >&2; exit 2; }
test "$(git -C "$HIDEGS_ROOT" rev-parse HEAD)" = "$PIN" || { echo "HiDeGS checkout is not pinned to $PIN" >&2; exit 2; }
test -f "$DEPTH_WEIGHTS" || { echo "Missing Depth Anything V2 weights: $DEPTH_WEIGHTS" >&2; exit 2; }
if [[ -n "$PREPARED_DATASET" ]]; then
  test -d "$DATASET/images" || { echo "Missing prepared images: $DATASET/images" >&2; exit 2; }
  test -d "$DATASET/sparse/0" || { echo "Missing prepared COLMAP: $DATASET/sparse/0" >&2; exit 2; }
  test -f "$DATASET/sparse/0/depth_params.json" || { echo "Missing prepared depth calibration: $DATASET/sparse/0/depth_params.json" >&2; exit 2; }
  test -d "$DEPTHS" || { echo "Missing prepared depth maps: $DEPTHS" >&2; exit 2; }
else
  test -d "$SOURCE_DATASET/images" || { echo "Missing source images: $SOURCE_DATASET/images" >&2; exit 2; }
  test -d "$SOURCE_DATASET/colmap/sparse/0" || { echo "Missing source COLMAP: $SOURCE_DATASET/colmap/sparse/0" >&2; exit 2; }
fi
test ! -e "$RUN_ROOT" || { echo "Refusing to overwrite existing EXP-024 run: $RUN_ROOT" >&2; exit 2; }
test ! -e "$EVAL_ROOT" || { echo "Refusing to overwrite existing EXP-024 evaluation: $EVAL_ROOT" >&2; exit 2; }

mkdir -p "$MODEL"
if [[ -z "$PREPARED_DATASET" ]]; then
  mkdir -p "$DATASET" "$DEPTHS"
  ln -s "$SOURCE_DATASET/images" "$DATASET/images"
  ln -s "$SOURCE_DATASET/colmap/sparse" "$DATASET/sparse"
fi
git -C "$HIDEGS_ROOT" rev-parse HEAD > "$RUN_ROOT/hidegs_commit.txt"
"$PYTHON" -m pip freeze > "$RUN_ROOT/pip_freeze.txt"
nvidia-smi -q > "$RUN_ROOT/gpu_info.txt"
date --iso-8601=seconds > "$RUN_ROOT/started_at.txt"

nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader,nounits --loop-ms=1000 > "$RUN_ROOT/vram_mib.csv" &
monitor_pid=$!
trap 'status=$?; kill "$monitor_pid" 2>/dev/null || true; date --iso-8601=seconds > "$RUN_ROOT/finished_at.txt"; echo "$status" > "$RUN_ROOT/exit_code.txt"' EXIT

"$PYTHON" -c 'import torch; assert torch.cuda.is_available(); import diff_gaussian_rasterization, gaussian_hierarchy, simple_knn'

if [[ -z "$PREPARED_DATASET" ]]; then
  cd "$HIDEGS_ROOT/submodules/Depth-Anything-V2"
  "$PYTHON" run.py --encoder vitl --pred-only --grayscale --img-path "$DATASET/images" --outdir "$DEPTHS" 2>&1 | tee "$RUN_ROOT/depth.log"

  cd "$HIDEGS_ROOT/preprocess"
  "$PYTHON" make_depth_scale.py --base_dir "$DATASET" --depths_dir "$DEPTHS" \
    --model_type txt 2>&1 | tee "$RUN_ROOT/depth_scale.log"
else
  echo "Using prepared dataset: $DATASET" | tee "$RUN_ROOT/prepared_dataset.log"
fi

cd "$HIDEGS_ROOT"
"$PYTHON" train.py \
  -s "$DATASET" -m "$MODEL" -i images --depths depths \
  --iterations 3000 --position_lr_max_steps 3000 --save_iterations 3000 \
  --densify_until_iter 1900 --densify_from_iter 100 --quiet 2>&1 | tee "$RUN_ROOT/train.log"

cd "$ROOT"
"$PYTHON" scripts/render_hidegs_targets.py \
  --manifest "$MANIFEST" --model "$MODEL" --output "$RENDERS" \
  --hidegs-root "$HIDEGS_ROOT" --iteration 3000 2>&1 | tee "$RUN_ROOT/render.log"

mkdir -p "$EVAL_ROOT"
PYTHONPATH=src:$ROOT/scripts "$PYTHON" scripts/eval_hidegs_gate.py \
  --manifest "$MANIFEST" --renders "$RENDERS" \
  --baseline-renders "$BASELINE_RENDERS" --baseline "$BASELINE" \
  --output "$EVAL_ROOT/gate_result.json" 2>&1 | tee "$EVAL_ROOT/eval.log"
