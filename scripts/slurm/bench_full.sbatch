#!/bin/bash
# Full-tier (916 videos) baseline benchmark, single GPU, node-b (project/venv/model/dataset are on node-b's local /scratch).
#
# Usage (from anywhere):   sbatch bench_full.sbatch
# Runs configs/bench/baseline_full.yaml once per modality, cheapest first, so a time-limit kill loses at most the video run:
#   text -> audio -> video      (override: MODALITIES="text video")
# Expected wall time (ESTIMATE from dev: 5.71 s/video video, 0.58 s/video audio; full mean duration 268 s vs dev 270 s;
# 5 passes = 1 warm-up + 3 repeats + 1 stage pass): text ~2 min, audio ~45 min, video ~7.3 h => ~8.2 h.
# Env knobs (exported before sbatch):
#   SMOKE=1          limit=4 videos, repeats=1, stage_repeats=1, --plumbing-only (not of record; does not overwrite references)
#   MODALITIES="..." modalities to run, in order
#   BENCH_ARGS=".."  extra args for every `benchmark.run` call
# Each run writes results/<run_id>/ at its end; results live on node-b's scratch (purged ~15 days after last modification):
# copy them to /home afterwards, e.g. rsync -a results/ <backup-dir>/results/
#
#SBATCH --job-name=fastpath-full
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

CONFIG=configs/bench/baseline_full.yaml
[ -f "$CONFIG" ] || { echo "config not found: $CONFIG" >&2; exit 2; }

echo "job ${SLURM_JOB_ID:-local} on $(hostname) at $(date)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}  cpus=$(nproc)"
nvidia-smi --query-gpu=index,name,driver_version,memory.used --format=csv,noheader
uv run python scripts/check_env.py
# the benchmark reads dataset/full: verify it (size + sha256 vs the committed manifest) before spending GPU hours
uv run python scripts/download_dataset.py --tier full --verify-only

extra=()
if [ "${SMOKE:-0}" = 1 ]; then
  extra+=(--plumbing-only --set workload.limit=4 --set repeats=1 --set stage_repeats=1 --set warmup=1)
  echo "SMOKE mode: results are not of record"
fi
# shellcheck disable=SC2206
extra+=(${BENCH_ARGS:-})

for m in ${MODALITIES:-text audio video}; do
  echo "== full / $m  $(date +%T)"
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader || true
  uv run python -m benchmark.run --config "$CONFIG" --set "workload.modality=$m" "${extra[@]}"
done
echo "all done $(date)"
