#!/bin/bash
# Single-GPU benchmark job on node-b (model and dataset live on node-b's node-local /scratch; the venv is shared in ~/venvs/omni-embed).
#
# Usage (from anywhere):
#   sbatch bench.sbatch <config.yaml> [<config.yaml> ...]     # configs run sequentially, paths relative to the project
# Env knobs (exported before sbatch; sbatch passes the environment through):
#   SMOKE=1        limit=4 videos, repeats=1, stage_repeats=1, --plumbing-only (results NOT of record)
#   BENCH_ARGS=..  extra args appended to every `benchmark.run` call (e.g. "--set workload.modality=audio")
# Override the wall limit at submit time: sbatch --time=12:00:00 bench.sbatch ...
#
#SBATCH --job-name=fastpath-bench
##SBATCH --partition=<your-partition>   # set for your cluster
##SBATCH --account=<your-account>
##SBATCH --qos=<your-qos>
##SBATCH --nodelist=<node>   # we pinned one L40S node so all runs share a machine
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=62G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$PROJECT"
export UV_HTTP_TIMEOUT=300
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export UV_CACHE_DIR=${UV_CACHE_DIR:-$HOME/.cache/uv}
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$HOME/venvs/omni-embed}"   # shared NFS venv, same path on every node
export UV_LINK_MODE=copy

if [ "$#" -eq 0 ]; then
  echo "usage: sbatch bench.sbatch <config.yaml> ..." >&2
  exit 2
fi
for cfg in "$@"; do
  [ -f "$cfg" ] || { echo "config not found: $cfg" >&2; exit 2; }
done

echo "job ${SLURM_JOB_ID:-local} on $(hostname) at $(date)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}  cpus=$(nproc)"
nvidia-smi --query-gpu=index,name,driver_version,memory.used --format=csv,noheader
uv run python scripts/check_env.py

extra=()
if [ "${SMOKE:-0}" = 1 ]; then
  extra+=(--plumbing-only --set workload.limit=4 --set repeats=1 --set stage_repeats=1 --set warmup=1)
  echo "SMOKE mode: results are not of record"
fi
# shellcheck disable=SC2206
extra+=(${BENCH_ARGS:-})

for cfg in "$@"; do
  echo "== $cfg  $(date +%T)"
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader || true
  uv run python -m benchmark.run --config "$cfg" "${extra[@]}"
done
echo "all done $(date)"
