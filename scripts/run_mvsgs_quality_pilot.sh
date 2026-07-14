#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
MVSGS_ROOT=${MVSGS_ROOT:-"$ROOT/external/MVSGaussian"}
DATA_ROOT=${DATA_ROOT:-"$ROOT/outputs/processed/hcm0031_public"}
RUN_ROOT=${RUN_ROOT:-"$ROOT/outputs/challengers/mvsgs/hcm0031_public/exp029"}
EVAL_ROOT=${EVAL_ROOT:-"$ROOT/outputs/evaluation/hcm0031_public/mvsgs_gate"}
PYTHON=${PYTHON:-"/home/thuan/miniconda3/envs/mvsgs/bin/python"}
CONDA=${CONDA:-"/home/thuan/miniconda3/bin/conda"}
COMMIT=86ee0df0058a866733b5d778c05774d79297d6f5
CHECKPOINT="$MVSGS_ROOT/trained_model/mvsgs/dtu_pretrain/latest.pth"

cd "$ROOT"
python scripts/project_harness.py gate EXP-029
test -f "$DATA_ROOT/manifest.json"
mkdir -p "$RUN_ROOT" "$EVAL_ROOT"

if [[ ! -d "$MVSGS_ROOT/.git" ]]; then
  mkdir -p "$(dirname "$MVSGS_ROOT")"
  git clone https://github.com/TQTQliu/MVSGaussian.git "$MVSGS_ROOT"
fi
git -C "$MVSGS_ROOT" checkout --detach "$COMMIT"

if [[ ! -s "$CHECKPOINT" ]]; then
  echo "Missing public MVSGaussian checkpoint: $CHECKPOINT" >&2
  exit 2
fi

DEPS_MARKER="$RUN_ROOT/.dependencies-ready"
if [[ ! -x "$PYTHON" ]]; then
  "$CONDA" create -y -n mvsgs python=3.7.13 pip \
    --no-channel-priority
fi
MVSGS_ENV=$(dirname "$(dirname "$PYTHON")")
BUILD_ENV=${BUILD_ENV:-mvsgs-build10}
BUILD_ENV_PATH="$HOME/miniconda3/envs/$BUILD_ENV"
if [[ ! -x "$BUILD_ENV_PATH/bin/x86_64-conda-linux-gnu-g++" ]]; then
  "$CONDA" create -y -n "$BUILD_ENV" \
    --override-channels -c conda-forge \
    gcc_linux-64=10.4.0 gxx_linux-64=10.4.0
fi
export CC="$BUILD_ENV_PATH/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$BUILD_ENV_PATH/bin/x86_64-conda-linux-gnu-g++"
export CUDAHOSTCXX="$CXX"
# Conda's Python sysconfig injects compiler_compat/ld, whose glibc lookup is
# incompatible with this host.  Use the build toolchain directly for extension linking.
export LDSHARED="${LDSHARED:-$CXX -shared}"
export CPATH="/usr/include:/usr/include/x86_64-linux-gnu${CPATH:+:$CPATH}"
if [[ ! -x "$MVSGS_ENV/bin/nvcc" ]] || ! "$MVSGS_ENV/bin/nvcc" --version 2>/dev/null | grep -q 'release 11.6'; then
  "$CONDA" install -y -n mvsgs \
    --override-channels -c nvidia/label/cuda-11.6.0 \
    cuda-toolkit=11.6.0
fi
CUDA_HOME=${CUDA_HOME:-$MVSGS_ENV}
export CUDA_HOME
test -x "$CUDA_HOME/bin/nvcc"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib:$CUDA_HOME/lib64:$CUDA_HOME/targets/x86_64-linux/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [[ ! -f "$DEPS_MARKER" ]]; then
  sed -E '/^imageio\[(ffmpeg|pyav)\]/d' "$MVSGS_ROOT/requirements.txt" > "$RUN_ROOT/requirements-exp029.txt"
  "$PYTHON" -m pip install -r "$RUN_ROOT/requirements-exp029.txt"
  "$PYTHON" -m pip install torch==1.13.1+cu116 torchvision==0.14.1+cu116 torchaudio==0.13.1 --extra-index-url https://download.pytorch.org/whl/cu116
  MAX_JOBS=1 "$PYTHON" -m pip install --no-build-isolation "$MVSGS_ROOT/lib/submodules/diff-gaussian-rasterization" "$MVSGS_ROOT/lib/submodules/simple-knn"
  touch "$DEPS_MARKER"
fi
test -x "$PYTHON"

mkdir -p "$MVSGS_ROOT/lib/datasets" "$MVSGS_ROOT/lib/evaluators" "$MVSGS_ROOT/trained_model/run/dtu_pretrain"
cp "$ROOT/scripts/mvsgs_contest_dataset.py" "$MVSGS_ROOT/lib/datasets/mvsgs_contest.py"
cp "$ROOT/scripts/mvsgs_contest_evaluator.py" "$MVSGS_ROOT/lib/evaluators/mvsgs_contest.py"
if [[ ! -e "$MVSGS_ROOT/trained_model/run/dtu_pretrain/latest.pth" ]]; then
  ln -s "$CHECKPOINT" "$MVSGS_ROOT/trained_model/run/dtu_pretrain/latest.pth"
fi

export PYTHONPATH="$ROOT/src:$MVSGS_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
cd "$MVSGS_ROOT"

echo "Starting EXP-029; output is user-owned and must be returned for verification."
"$PYTHON" "$MVSGS_ROOT/run.py" \
  --type evaluate \
  --cfg_file "$MVSGS_ROOT/configs/mvsgs/colmap_eval.yaml" \
  test_dataset_module lib.datasets.mvsgs_contest \
  evaluator_module lib.evaluators.mvsgs_contest \
  test_dataset.data_root "$DATA_ROOT" \
  test_dataset.scene hcm0031_public \
  test_dataset.split test \
  test_dataset.input_h_w "[480,640]" \
  mvsgs.scale_factor 1 \
  mvsgs.test_input_views 3 \
  mvsgs.cas_config.render_scale "[0.25,0.5]" \
  mvsgs.eval_center False \
  save_result True \
  eval_lpips False \
  result_dir "$RUN_ROOT" \
  save_tag exp029 \
  2>&1 | tee "$RUN_ROOT/mvsgs_terminal.log"

RESULT_DIR=$(find "$RUN_ROOT" -type f -name 'DJI_*.JPG' -printf '%h\n' | sort -u | head -n 1)
test -n "$RESULT_DIR"
if [[ -e "$RUN_ROOT/renders" ]]; then
  echo "Refusing to overwrite existing render directory; choose a fresh RUN_ROOT." >&2
  exit 2
fi
mkdir -p "$RUN_ROOT/renders"
find "$RESULT_DIR" -maxdepth 1 -type f -name 'DJI_*.JPG' -exec cp {} "$RUN_ROOT/renders/" \;
test "$(find "$RUN_ROOT/renders" -maxdepth 1 -type f -name 'DJI_*.JPG' | wc -l)" -eq 50

"$PYTHON" "$ROOT/scripts/eval_mvsgs_gate.py" \
  --manifest "$DATA_ROOT/manifest.json" \
  --renders "$RUN_ROOT/renders" \
  --baseline-renders "$ROOT/outputs/runs/hcm0031_public/phase2_real/public-all-images-aa-lessdown-30k-gate-v1/03_render_eval/renders/target" \
  --baseline "$ROOT/outputs/evaluation/hcm0031_public/fregs_gate/baseline.json" \
  --output "$EVAL_ROOT/gate_result.json"

echo "Return the complete terminal output plus: $EVAL_ROOT/gate_result.json"
