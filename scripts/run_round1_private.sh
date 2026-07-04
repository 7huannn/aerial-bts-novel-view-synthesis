#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

NS_PYTHON="${NS_PYTHON:-/home/thuan/miniconda3/envs/py311/bin/python}"
PRIVATE_ROOT="${PRIVATE_ROOT:-$ROOT_DIR/VAI_NVS_DATA/phase1/private_set1}"
OUTPUT_TAG="${OUTPUT_TAG:-phase2-aa-30k}"
FINAL_DIR="${FINAL_DIR:-final}"
SAFE_PROFILE="${SAFE_PROFILE:-4060-laptop}"
MAX_ITERS="${MAX_ITERS:-30000}"
PIPELINE_NAME="${PIPELINE_NAME:-phase2_real}"
PHASE2_PROFILE="${PHASE2_PROFILE:-aa}"
PYTHONPATH_PREFIX="${PYTHONPATH_PREFIX:-src}"
BASELINE_OUTPUT_TAG="${BASELINE_OUTPUT_TAG:-phase1-real-qfix-10k}"

if [[ ! -d "$PRIVATE_ROOT" ]]; then
  echo "Missing PRIVATE_ROOT: $PRIVATE_ROOT" >&2
  exit 1
fi

run_py() {
  PYTHONPATH="$PYTHONPATH_PREFIX" "$NS_PYTHON" -m aerial_bts_nvs "$@"
}

scene_id_from_dir() {
  local scene_dir="$1"
  local scene_name
  scene_name="$(basename "$scene_dir")"
  printf '%s_private\n' "$(printf '%s' "$scene_name" | tr '[:upper:]' '[:lower:]')"
}

scene_report_ready() {
  local scene_dir="$1"
  local scene_name
  scene_name="$(basename "$scene_dir")"
  local report="$FINAL_DIR/_reports/$scene_name/phase3_manifest.json"
  [[ -f "$report" ]] && grep -q '"status": "ready"' "$report"
}

phase2_ready() {
  local scene_id="$1"
  local metrics="outputs/runs/$scene_id/$PIPELINE_NAME/$OUTPUT_TAG/03_render_eval/validation/render_metrics.json"
  [[ -f "$metrics" ]]
}

processed_ready() {
  local scene_id="$1"
  [[ -f "outputs/processed/$scene_id/manifest.json" ]]
}

import_if_missing() {
  local source_scene="$1"
  local scene_id="$2"
  if [[ -f "outputs/processed/$scene_id/manifest.json" ]]; then
    echo "[skip] import $scene_id"
    return
  fi
  echo "[run] import $scene_id"
  run_py import-vai-scene \
    --project-root . \
    --source-scene "$source_scene" \
    --scene-id "$scene_id"
}

prepare_processed_if_missing() {
  local scene_id="$1"
  if processed_ready "$scene_id"; then
    echo "[skip] scaffold $scene_id"
    return
  fi
  echo "[run] scaffold $scene_id"
  SCENE_ID="$scene_id" PROJECT_ROOT="$ROOT_DIR" PYTHONPATH="$PYTHONPATH_PREFIX" "$NS_PYTHON" - <<'PY'
from pathlib import Path
import os

from aerial_bts_nvs.common.layout import processed_data_root, raw_data_root
from aerial_bts_nvs.pipelines.scaffold.stage_01_inventory import stage_01_inventory
from aerial_bts_nvs.pipelines.scaffold.stage_02_pose_qa import stage_02_pose_qa
from aerial_bts_nvs.pipelines.scaffold.stage_03_masking import stage_03_masking
from aerial_bts_nvs.pipelines.scaffold.stage_04_geometry_prior import stage_04_geometry_prior

project_root = Path(os.environ["PROJECT_ROOT"]).resolve()
scene_id = os.environ["SCENE_ID"]
scene_dir = raw_data_root(project_root) / scene_id
processed_root = processed_data_root(project_root)
manifest_path = stage_01_inventory(scene_dir, processed_root)
stage_02_pose_qa(manifest_path)
stage_03_masking(manifest_path)
stage_04_geometry_prior(manifest_path)
PY
}

train_if_missing() {
  local scene_id="$1"
  local prepare_report="outputs/runs/_env/$PIPELINE_NAME/$OUTPUT_TAG/00_prepare_env_gsplat/prepare_report.json"
  if phase2_ready "$scene_id"; then
    echo "[skip] phase2-real $scene_id"
    return
  fi
  echo "[run] phase2-real $scene_id"
  local -a extra_args=()
  if [[ -f "$prepare_report" ]]; then
    extra_args+=(--skip-prepare)
  fi
  run_py phase2-real \
    --project-root . \
    --scene-id "$scene_id" \
    --ns-python "$NS_PYTHON" \
    --output-tag "$OUTPUT_TAG" \
    --safe-profile "$SAFE_PROFILE" \
    --max-num-iterations "$MAX_ITERS" \
    --phase2-profile "$PHASE2_PROFILE" \
    --baseline-output-tag "$BASELINE_OUTPUT_TAG" \
    "${extra_args[@]}"
}

finalize_scene() {
  local scene_dir="$1"
  local scene_id="$2"
  if scene_report_ready "$scene_dir"; then
    echo "[skip] finalize $scene_id"
    return
  fi
  echo "[run] finalize $scene_id"
  run_py phase3-finalize \
    --project-root . \
    --scene-id "$scene_id" \
    --pipeline-name "$PIPELINE_NAME" \
    --output-tag "$OUTPUT_TAG" \
    --final-dir "$FINAL_DIR" \
    --clean-final-scene
}

main() {
  local scenes=()
  if [[ $# -gt 0 ]]; then
    for name in "$@"; do
      scenes+=("$PRIVATE_ROOT/$name")
    done
  else
    while IFS= read -r path; do
      scenes+=("$path")
    done < <(find "$PRIVATE_ROOT" -mindepth 1 -maxdepth 1 -type d | sort)
  fi

  for scene_dir in "${scenes[@]}"; do
    if [[ ! -d "$scene_dir" ]]; then
      echo "[warn] skip missing dir: $scene_dir" >&2
      continue
    fi
    scene_id="$(scene_id_from_dir "$scene_dir")"
    echo "=== $(basename "$scene_dir") -> $scene_id ==="
    import_if_missing "$scene_dir" "$scene_id"
    prepare_processed_if_missing "$scene_id"
    train_if_missing "$scene_id"
    finalize_scene "$scene_dir" "$scene_id"
  done

  echo "[done] final reports:"
  echo "  $FINAL_DIR/_reports/phase3_manifest.json"
}

main "$@"
