#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -z "${PROJECT_HARNESS_SCRATCH:-}" ]]; then
  exec python "$ROOT/scripts/project_harness.py" run EXP-026 -- bash "$0" "$@"
fi
cd "$ROOT"

PYTHON="${PYTHON:-/home/thuan/miniconda3/envs/py311/bin/python}"
TAG="phase2-final-all-images-30k"
POLICY="configs/final_all_images_policy.json"
FINAL_DIR="final_all_images"
ARCHIVE="outputs/submissions/phase1-all-images-q97.zip"

export PATH="$(dirname "$PYTHON"):$PATH"
export PYTHONPATH="src"
export ALLOW_FULL_TRAIN=1

gsplat_so="$HOME/.cache/torch_extensions/py311_cu130/gsplat_cuda/gsplat_cuda.so"
if [[ ! -f "$gsplat_so" ]]; then
  echo "Missing retained gsplat extension: $gsplat_so" >&2
  exit 1
fi
mkdir -p "$TORCH_EXTENSIONS_DIR/gsplat_cuda"
cp "$gsplat_so" "$TORCH_EXTENSIONS_DIR/gsplat_cuda/gsplat_cuda.so"

current_run=""
cleanup_failed_run() {
  code=$?
  if [[ $code -ne 0 && -n "$current_run" ]]; then
    rm -rf "$current_run"
  fi
  exit "$code"
}
trap cleanup_failed_run EXIT

mapfile -t jobs < <("$PYTHON" - <<'PY'
import json
policy = json.load(open("configs/final_all_images_policy.json"))
for scene_id in policy["final_scene_order"]:
    print(scene_id, policy["scenes"][scene_id]["phase2_profile"])
PY
)

for job in "${jobs[@]}"; do
  read -r scene_id profile <<<"$job"
  metrics="outputs/runs/$scene_id/phase2_real/$TAG/03_render_eval/validation/render_metrics.json"
  run_root="outputs/runs/$scene_id/phase2_real/$TAG"
  if [[ -f "$metrics" ]]; then
    echo "[skip complete] $scene_id"
    continue
  fi
  if [[ -e "$run_root" ]]; then
    echo "Partial run requires inspection before resume: $run_root" >&2
    exit 1
  fi
  current_run="$run_root"
  extra=()
  if [[ -f "outputs/runs/_env/phase2_real/$TAG/00_prepare_env_gsplat/prepare_report.json" ]]; then
    extra+=(--skip-prepare)
  fi
  "$PYTHON" -m aerial_bts_nvs phase2-real \
    --project-root . \
    --scene-id "$scene_id" \
    --ns-python "$PYTHON" \
    --output-tag "$TAG" \
    --safe-profile 4060-laptop \
    --max-num-iterations 30000 \
    --phase2-profile "$profile" \
    --production-all-images \
    "${extra[@]}"
  current_run=""
done

"$PYTHON" scripts/finalize_mixed_submission.py \
  --project-root . --final-dir "$FINAL_DIR" --policy-path "$POLICY"
"$PYTHON" scripts/finalize_mixed_submission.py \
  --project-root . --final-dir "$FINAL_DIR" --policy-path "$POLICY" \
  --package-only --archive-path "$ARCHIVE" \
  --jpeg-quality 97 --max-archive-mib 350
trap - EXIT
