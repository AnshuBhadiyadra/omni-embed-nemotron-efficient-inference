#!/bin/bash
# Track B item 2: packed+Sage vs + FP8 MLP gate/up on the LLM only vs on LLM and ViT (fast.fp8_mlp), back to back on
# node-a, dev, N=2.
# Settings = measure_vit.sbatch M6 4x4 (workers 4, decode threads 4, depth 16). Results copied to $BACKUP_DIR (default ~/fastpath-backup)/results.
# Usage: sbatch scripts/slurm/fp8_dev.sbatch
#SBATCH --job-name=fastpath-fp8dev
##SBATCH --partition=<your-partition>   # set for your cluster
##SBATCH --account=<your-account>
##SBATCH --qos=<your-qos>
##SBATCH --nodelist=<node>   # we pinned one L40S node so all runs share a machine
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=62G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

set -uo pipefail
PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$PROJECT"
export UV_HTTP_TIMEOUT=300 HF_HOME=${HF_HOME:-$HOME/.cache/huggingface} UV_CACHE_DIR=${UV_CACHE_DIR:-$HOME/.cache/uv}
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$HOME/venvs/omni-embed}" UV_LINK_MODE=copy
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$HOME/.cache/torchinductor}
MARKER="$(mkdir -p "$PROJECT/logs"; mktemp "$PROJECT/logs/.marker-XXXXXX")"
trap 'find results -mindepth 1 -maxdepth 1 -type d -newer "$MARKER" ! -name "_*" -exec rsync -a {} "${BACKUP_DIR:-$HOME/fastpath-backup}/results/" \; ; cp -f "logs/fastpath-fp8dev-${SLURM_JOB_ID:-x}.out" "${BACKUP_DIR:-$HOME/fastpath-backup}/logs/" 2>/dev/null; rm -f "$MARKER"' EXIT
echo "job ${SLURM_JOB_ID:-local} on $(hostname) at $(date); $(git rev-parse --abbrev-ref HEAD) @ $(git rev-parse --short HEAD)"
OV=pipeline_args.fast.overlap
ARGS=(--set $OV.workers=4 --set $OV.torchcodec_threads=4 --set $OV.depth=16 --set repeats=2)
rc=0
export PYTHONPATH=$HOME/venvs/sage-overlay${PYTHONPATH:+:$PYTHONPATH}  # SageAttention 2.2.0 sm_89 build (sage_check.sbatch)
# arms: config | extra overrides (same job, back to back)
BASE=configs/bench/fast_gpupre_fused_packed_sage_dev.yaml
FP8C=configs/bench/fast_gpupre_fused_packed_sage_fp8_dev.yaml
ARMS=("$BASE|" "$FP8C|--set pipeline_args.fast.fp8_mlp.targets=[llm]" "$FP8C|")
for arm in "${ARMS[@]}"; do
  cfg=${arm%%|*}; extra=(${arm#*|})
  echo "== $cfg ${extra[*]:-}  $(date +%T)"
  uv run --frozen python -m benchmark.run --config "$cfg" "${ARGS[@]}" "${extra[@]}" || rc=1
done
echo "done $(date); rc=$rc"
exit $rc
