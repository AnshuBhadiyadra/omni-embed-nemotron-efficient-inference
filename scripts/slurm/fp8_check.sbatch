#!/bin/bash
# Plan item 2 (Track B): scripts/fp8_check.py on 12 dev videos (+12 for static-scale calibration): embedding
# cosine and GPU/ViT/LLM time for FP8 tensorwise MLP gate/up (fast.fp8_mlp) variants. DIAGNOSTIC.
# Usage: sbatch [--export=ALL,FP8_VARIANTS=a:b:c] scripts/slurm/fp8_check.sbatch
#SBATCH --job-name=fastpath-fp8
##SBATCH --partition=<your-partition>   # set for your cluster
##SBATCH --account=<your-account>
##SBATCH --qos=<your-qos>
##SBATCH --nodelist=<node>   # we pinned one L40S node so all runs share a machine
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=62G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

set -uo pipefail
PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$PROJECT"
export UV_HTTP_TIMEOUT=300 HF_HOME=${HF_HOME:-$HOME/.cache/huggingface} UV_CACHE_DIR=${UV_CACHE_DIR:-$HOME/.cache/uv}
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$HOME/venvs/omni-embed}" UV_LINK_MODE=copy
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$HOME/.cache/torchinductor}
JOB=${SLURM_JOB_ID:-x}
trap 'mkdir -p "${BACKUP_DIR:-$HOME/fastpath-backup}/results/_diag"; cp -f results/_diag/${JOB}-fp8* "${BACKUP_DIR:-$HOME/fastpath-backup}/results/_diag/" 2>/dev/null; cp -f "logs/fastpath-fp8-${JOB}.out" "${BACKUP_DIR:-$HOME/fastpath-backup}/logs/" 2>/dev/null' EXIT
echo "job $JOB on $(hostname) at $(date); $(git rev-parse --abbrev-ref HEAD) @ $(git rev-parse --short HEAD)"

uv run --frozen python scripts/fp8_check.py --config configs/bench/fast_gpupre_fused_packed_dev.yaml \
  --limit 12 --calib 12 ${FP8_VARIANTS:+--variants $FP8_VARIANTS} --out "results/_diag/${JOB}-fp8_check.json" \
  --save-scales "results/_diag/${JOB}-fp8_scales.json"
rc=$?
echo "done $(date); rc=$rc"
exit $rc
