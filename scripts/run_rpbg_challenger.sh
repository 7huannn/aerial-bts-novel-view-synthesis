#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
CONFIG=$(realpath "${1:?usage: run_rpbg_challenger.sh CONFIG [NAME]}")
NAME=${2:-hcm0031-rpbg-pilot}
ENV_ROOT=/home/thuan/miniconda3/envs/py311

export CUDA_HOME=$ENV_ROOT
export MAX_JOBS=1
export PATH=$ENV_ROOT/bin:$PATH
export PYTHONPATH=$ROOT/external/RPBG:$ROOT/external/RPBG/pcpr
export LD_LIBRARY_PATH=$ENV_ROOT/targets/x86_64-linux/lib:${LD_LIBRARY_PATH:-}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$ROOT/external/RPBG"
exec "$ENV_ROOT/bin/python" run.py --config "$CONFIG" --name "$NAME"
