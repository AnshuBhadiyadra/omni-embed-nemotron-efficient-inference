#!/bin/bash
# Plan item 1 (Track B): build SageAttention 2.2.0 for sm_89 into an isolated overlay (shared venv untouched),
# then scripts/sage_check.py on 12 dev videos (kernel speed/error on real LLM q/k/v + embedding cosine).
# Source: $BACKUP_DIR (default ~/fastpath-backup)/ext/SageAttention (thu-ml/SageAttention @ d1a57a5, copied from a local clone).
# Usage: sbatch scripts/slurm/sage_check.sbatch
#SBATCH --job-name=fastpath-sage
##SBATCH --partition=<your-partition>   # set for your cluster
##SBATCH --account=<your-account>
##SBATCH --qos=<your-qos>
##SBATCH --nodelist=<node>   # we pinned one L40S node so all runs share a machine
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=62G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out

set -uo pipefail
PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$PROJECT"
export UV_HTTP_TIMEOUT=300 HF_HOME=${HF_HOME:-$HOME/.cache/huggingface} UV_CACHE_DIR=${UV_CACHE_DIR:-$HOME/.cache/uv}
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$HOME/venvs/omni-embed}" UV_LINK_MODE=copy
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$HOME/.cache/torchinductor}
JOB=${SLURM_JOB_ID:-x}
trap 'mkdir -p "${BACKUP_DIR:-$HOME/fastpath-backup}/results/_diag"; cp -f results/_diag/${JOB}-sage* "${BACKUP_DIR:-$HOME/fastpath-backup}/results/_diag/" 2>/dev/null; cp -f "logs/fastpath-sage-${JOB}.out" "${BACKUP_DIR:-$HOME/fastpath-backup}/logs/" 2>/dev/null' EXIT
echo "job $JOB on $(hostname) at $(date); $(git rev-parse --abbrev-ref HEAD) @ $(git rev-parse --short HEAD)"
PY=$UV_PROJECT_ENVIRONMENT/bin/python
OVL=$HOME/venvs/sage-overlay
SRC=${BACKUP_DIR:-$HOME/fastpath-backup}/ext/SageAttention

if PYTHONPATH=$OVL $PY -c "import sageattention._qattn_sm89" 2>/dev/null; then
  echo "== sageattention already in $OVL"
else
  echo "== build $(date +%T)"
  export CUDA_HOME=/usr/local/cuda-12.8 PATH=/usr/local/cuda-12.8/bin:$PATH
  nvcc --version | tail -2
  BT=${SCRATCH:-$HOME}/.sage-buildtools
  if ! $PY -c "import setuptools, wheel, packaging, ninja" 2>/dev/null; then
    uv pip install --python "$PY" --target "$BT" "setuptools>=62,<75" "wheel>=0.38,<0.44" "packaging>=21,<24" ninja || exit 2
  fi
  BUILD=${SCRATCH:-$HOME}/sage-build
  rm -rf "$BUILD" && cp -r "$SRC" "$BUILD" && cd "$BUILD" || exit 2
  # torch 2.14 headers need C++20; upstream setup.py pins c++17 (fix from thu-ml/SageAttention#262 thread)
  sed -i 's/"-std=c++17"/"-std=c++20"/g' setup.py && grep -c 'std=c++20' setup.py
  PATH=$BT/bin:$PATH PYTHONPATH=$BT TORCH_CUDA_ARCH_LIST=8.9 EXT_PARALLEL=4 MAX_JOBS=16 \
    $PY setup.py bdist_wheel > "$BUILD.log" 2>&1
  grep -n -E "error|FAILED:" "$BUILD.log" | head -20; tail -5 "$BUILD.log"
  ls dist/*.whl || exit 2
  mkdir -p "${BACKUP_DIR:-$HOME/fastpath-backup}/ext/wheels" && cp dist/*.whl "${BACKUP_DIR:-$HOME/fastpath-backup}/ext/wheels/"
  uv pip install --python "$PY" --target "$OVL" --no-deps dist/*.whl || exit 2
  cd "$PROJECT"
  echo "== build done $(date +%T)"
fi
export PYTHONPATH=$OVL${PYTHONPATH:+:$PYTHONPATH}
$PY -c "import sageattention, sageattention._qattn_sm89 as m; print('sage ok', sageattention.__file__)" || exit 3

echo "== sage_check $(date +%T)"
uv run --frozen python scripts/sage_check.py --config configs/bench/fast_gpupre_fused_packed_dev.yaml \
  --limit 12 --out "results/_diag/${JOB}-sage_check.json"
rc=$?
echo "done $(date); rc=$rc"
exit $rc
