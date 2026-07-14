#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -z "${PROJECT_HARNESS_SCRATCH:-}" ]]; then
  exec python "$ROOT/scripts/project_harness.py" run EXP-028 -- bash "$0" "$@"
fi

PIN="dbc56449994a3c2e045d46fd46bed570239913f8"
CONDA="${CONDA:-$HOME/miniconda3/bin/conda}"
EVAL_PYTHON="${EVAL_PYTHON:-$HOME/miniconda3/envs/py311/bin/python}"
MANIFEST="${MANIFEST:-$ROOT/outputs/processed/hcm0031_public/manifest.json}"
BASELINE_RENDERS="${BASELINE_RENDERS:-$ROOT/outputs/runs/hcm0031_public/phase2_real/public-all-images-aa-lessdown-30k-gate-v1/03_render_eval/renders/target}"
RUN_ROOT="${RUN_ROOT:-$ROOT/outputs/challengers/gimm-vfi/hcm0031_public/exp028-flowformer-softsplat-fixed}"
EVAL_ROOT="${EVAL_ROOT:-$ROOT/outputs/evaluation/hcm0031_public/gimm_vfi_gate-softsplat-fixed}"
[[ "$RUN_ROOT" = /* ]] || RUN_ROOT="$ROOT/$RUN_ROOT"
[[ "$EVAL_ROOT" = /* ]] || EVAL_ROOT="$ROOT/$EVAL_ROOT"
SCRATCH="$PROJECT_HARNESS_SCRATCH/exp028"
GIMM_ROOT="$SCRATCH/GIMM-VFI"
ENV_ROOT="$SCRATCH/gimm-env"
WEIGHTS="$SCRATCH/weights"
RAW_RENDERS="$SCRATCH/renders"
EVAL_RESULT="$SCRATCH/gate_result.json"
SELECTED="$RUN_ROOT/selected"

cd "$ROOT"
python scripts/project_harness.py gate EXP-028
test -x "$CONDA" || { echo "Missing Conda executable: $CONDA" >&2; exit 2; }
test -x "$EVAL_PYTHON" || { echo "Missing evaluation Python: $EVAL_PYTHON" >&2; exit 2; }
test -f "$MANIFEST" || { echo "Missing manifest: $MANIFEST" >&2; exit 2; }
test -d "$BASELINE_RENDERS" || { echo "Missing baseline renders: $BASELINE_RENDERS" >&2; exit 2; }
test ! -e "$RUN_ROOT" || { echo "Refusing to overwrite EXP-028 run: $RUN_ROOT" >&2; exit 2; }
test ! -e "$EVAL_ROOT" || { echo "Refusing to overwrite EXP-028 evaluation: $EVAL_ROOT" >&2; exit 2; }

mkdir -p "$RUN_ROOT" "$SCRATCH" "$WEIGHTS" "$RAW_RENDERS"
exec > >(tee "$RUN_ROOT/pilot.log") 2>&1
date --iso-8601=seconds > "$RUN_ROOT/started_at.txt"
retain_selected=0
monitor_pid=""
cleanup() {
  status=$?
  if [[ -n "$monitor_pid" ]]; then
    kill "$monitor_pid" 2>/dev/null || true
  fi
  if [[ "$retain_selected" != 1 ]]; then
    rm -rf "$SELECTED"
  fi
  date --iso-8601=seconds > "$RUN_ROOT/finished_at.txt"
  printf '%s\n' "$status" > "$RUN_ROOT/exit_code.txt"
}
trap cleanup EXIT

python scripts/gimm_vfi_pilot.py plan --manifest "$MANIFEST" --output "$RUN_ROOT/bracket_plan.json"
python -c 'import json,sys; p=json.load(open(sys.argv[1])); assert (p["target_count"],p["bracketed_count"],p["close_count"]) == (50,50,40), p' "$RUN_ROOT/bracket_plan.json"
"$EVAL_PYTHON" -c 'import cv2, lpips, torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.is_available())'
nvidia-smi -q > "$RUN_ROOT/gpu_info.txt"

git init -q "$GIMM_ROOT"
git -C "$GIMM_ROOT" remote add origin https://github.com/GSeanCDAT/GIMM-VFI.git
git -C "$GIMM_ROOT" fetch -q --depth 1 origin "$PIN"
git -C "$GIMM_ROOT" checkout -q --detach FETCH_HEAD
test "$(git -C "$GIMM_ROOT" rev-parse HEAD)" = "$PIN"
printf '%s\n' "$PIN" > "$RUN_ROOT/gimm_vfi_commit.txt"

"$CONDA" create --prefix "$ENV_ROOT" python=3.9 pip -y
ENV_PYTHON="$ENV_ROOT/bin/python"
"$CONDA" install --prefix "$ENV_ROOT" --override-channels \
  -c nvidia/label/cuda-11.7.0 cuda-libraries=11.7.0 -y
export LD_LIBRARY_PATH="$ENV_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDA_HOME="$ENV_ROOT"
"$ENV_PYTHON" -m pip install --no-cache-dir \
  torch==1.13.1+cu117 torchvision==0.14.1+cu117 \
  --extra-index-url https://download.pytorch.org/whl/cu117
"$ENV_PYTHON" -m pip install --no-cache-dir \
  cupy-cuda11x==11.6.0 numpy==1.23.5 Pillow==9.5.0 PyYAML==6.0.1 \
  easydict==1.9 einops==0.6.1 omegaconf==2.3.0 yacs==0.1.6 \
  loguru==0.7.2 scipy==1.10.1 timm==0.4.12 tqdm==4.66.5
"$ENV_PYTHON" -m pip freeze > "$RUN_ROOT/pip_freeze.txt"
"$CONDA" list --prefix "$ENV_ROOT" --explicit > "$RUN_ROOT/conda_explicit.txt"
"$ENV_PYTHON" -c 'import torch; import cupy as cp; assert torch.cuda.is_available(); assert int(cp.arange(4).sum().get()) == 6; print(torch.__version__, cp.__version__)'
PYTHONPATH="$GIMM_ROOT/src" "$ENV_PYTHON" -c 'import torch; from models.generalizable_INR.modules.softsplat import softsplat; x=torch.ones(1,1,4,4,device="cuda"); flow=torch.zeros(1,2,4,4,device="cuda"); y=softsplat(x,flow,None,"sum"); torch.cuda.synchronize(); assert torch.equal(x,y); print("softsplat CUDA preflight passed")'

download_weight() {
  name="$1"
  expected="$2"
  curl --fail --location --retry 3 --continue-at - \
    "https://huggingface.co/GSean/GIMM-VFI/resolve/main/$name" -o "$WEIGHTS/$name"
  printf '%s  %s\n' "$expected" "$WEIGHTS/$name" | sha256sum --check -
}
download_weight flowformer_sintel.pth a7ae0cf958312bea17a0b01fe95b34a4fe3ff0c937d0dee3afeec872bd506ac8
download_weight gimmvfi_f_arb.pt e0ad627ea021b4234cd8ce33341d27abd505310b7d380e4c6cfbc8909f993a2e
download_weight gimmvfi_f_arb_lpips.pt f2d52a1424d857a921e56fb82d9312ec27d58bbcbd58a7c3534593b9e6157858
sha256sum "$WEIGHTS"/* > "$RUN_ROOT/weight_sha256.txt"
mkdir -p "$GIMM_ROOT/pretrained_ckpt"
ln -s "$WEIGHTS/flowformer_sintel.pth" "$GIMM_ROOT/pretrained_ckpt/flowformer_sintel.pth"

nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader,nounits --loop-ms=1000 > "$RUN_ROOT/vram_mib.csv" &
monitor_pid=$!

"$ENV_PYTHON" scripts/gimm_vfi_pilot.py render \
  --manifest "$MANIFEST" --plan "$RUN_ROOT/bracket_plan.json" \
  --gimm-root "$GIMM_ROOT" --checkpoint "$WEIGHTS/gimmvfi_f_arb.pt" \
  --output "$RAW_RENDERS/distortion" --ds-factor 0.5
cp "$RAW_RENDERS/distortion/render_metadata.json" "$RUN_ROOT/distortion_render_metadata.json"
"$ENV_PYTHON" scripts/gimm_vfi_pilot.py render \
  --manifest "$MANIFEST" --plan "$RUN_ROOT/bracket_plan.json" \
  --gimm-root "$GIMM_ROOT" --checkpoint "$WEIGHTS/gimmvfi_f_arb_lpips.pt" \
  --output "$RAW_RENDERS/lpips" --ds-factor 0.5
cp "$RAW_RENDERS/lpips/render_metadata.json" "$RUN_ROOT/lpips_render_metadata.json"

PYTHONPATH="$ROOT/src" "$EVAL_PYTHON" scripts/gimm_vfi_pilot.py evaluate \
  --manifest "$MANIFEST" --plan "$RUN_ROOT/bracket_plan.json" \
  --baseline-renders "$BASELINE_RENDERS" \
  --distortion-renders "$RAW_RENDERS/distortion" \
  --lpips-renders "$RAW_RENDERS/lpips" \
  --selected-output "$SELECTED" --output "$EVAL_RESULT"

mkdir -p "$EVAL_ROOT"
cp "$EVAL_RESULT" "$EVAL_ROOT/gate_result.json"
best_status="$("$EVAL_PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["best_status"])' "$EVAL_RESULT")"
if [[ "$best_status" = "metrics_pass_pending_native_review" ]]; then
  retain_selected=1
  echo "EXP-028 metrics passed; retained the best exact-50 hybrid at $SELECTED for native review."
else
  rm -rf "$SELECTED"
  echo "EXP-028 missed its metric gate; raw renders and all temporary resources will be deleted by the harness."
fi
echo "Gate result: $EVAL_ROOT/gate_result.json"
