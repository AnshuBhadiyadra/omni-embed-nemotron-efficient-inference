#!/bin/bash
# Track B item 1: SageAttention on the LLM (fast.sage_attention) vs the same config without, back to back on node-a, dev, N=2.
# Settings = measure_vit.sbatch M6 4x4 (workers 4, decode threads 4, depth 16). Results copied to $BACKUP_DIR (default ~/fastpath-backup)/results.
# Usage: sbatch scripts/slurm/sage_dev.sbatch
#SBATCH --job-name=fastpath-sagedev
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
MARKER="$(mkdir -p "$PROJECT/logs"; mktemp "$PROJECT/logs/.marker-XXXXXX")"
trap 'find results -mindepth 1 -maxdepth 1 -type d -newer "$MARKER" ! -name "_*" -exec rsync -a {} "${BACKUP_DIR:-$HOME/fastpath-backup}/results/" \; ; cp -f "logs/fastpath-sagedev-${SLURM_JOB_ID:-x}.out" "${BACKUP_DIR:-$HOME/fastpath-backup}/logs/" 2>/dev/null; rm -f "$MARKER"' EXIT
echo "job ${SLURM_JOB_ID:-local} on $(hostname) at $(date); $(git rev-parse --abbrev-ref HEAD) @ $(git rev-parse --short HEAD)"
OV=pipeline_args.fast.overlap
ARGS=(--set $OV.workers=4 --set $OV.torchcodec_threads=4 --set $OV.depth=16 --set repeats=2)
rc=0
export PYTHONPATH=$HOME/venvs/sage-overlay${PYTHONPATH:+:$PYTHONPATH}  # SageAttention 2.2.0 sm_89 build (sage_check.sbatch)
SAGE=(${SAGE_SET:-})  # e.g. SAGE_SET="--set pipeline_args.fast.sage_attention.kwargs.pv_accum_dtype=fp32+fp32"
for cfg in configs/bench/fast_gpupre_fused_packed_dev.yaml configs/bench/fast_gpupre_fused_packed_sage_dev.yaml; do
  echo "== $cfg  $(date +%T)"
  extra=(); [[ $cfg == *sage* ]] && extra=("${SAGE[@]}")  # overrides only for the Sage config
  uv run --frozen python -m benchmark.run --config "$cfg" "${ARGS[@]}" "${extra[@]}" || rc=1
done
echo "done $(date); rc=$rc"
exit $rc
