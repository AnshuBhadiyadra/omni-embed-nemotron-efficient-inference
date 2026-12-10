#!/bin/bash
# `fast` pipeline (exact fixes) on the dev tier, single GPU, node-a (model + dataset + results are on node-a's node-local /scratch;
# the venv is the shared ~/venvs/omni-embed).
#
# Usage:   sbatch scripts/slurm/fast_dev.sbatch
# Order (stop-on-failure, cheapest-risk first):
#   0. baseline reference embeddings (configs/bench/baseline_dev.yaml, 1 timed pass, no warm-up/stage pass). Needed because
#      results/_cache (the cosine-gate reference) does not exist on node-a. Its timing is NOT of record.
#      BASELINE_FULL=1 runs the baseline with its normal protocol instead (warm-up 1 + 3 repeats + stage pass, ~+55 min):
#      do this if speedups are to be compared on node-a (node-b CPUs differ; decode is CPU-bound, so cross-node ratios are invalid).
#   1. fast_lean_dev  2. fast_fa2_dev  3. fast_overlap_dev        (override: CONFIGS="configs/bench/fast_vit_dev.yaml ...")
# Env knobs: SMOKE=1 (4 videos, 1 repeat, plumbing-only; baseline reference NOT written, so the gate says MISSING),
#            BENCH_ARGS=".." (appended to every benchmark.run call).
# ESTIMATE (UNVERIFIED), from the 4-video smoke on 2026-11-16 and baseline 5.7 s/video x 146 videos: baseline ref ~15 min;
#   lean 5 passes x ~13 min = ~65 min; fa2 5 x ~11.5 min = ~58 min; overlap 5 x ~9 min = ~46 min; + model loads / query encoding ~10 min
#   => ~3.2 h (BASELINE_FULL=1: ~4.1 h). Limit set to 6 h.
# Copy results/ to /home afterwards (/scratch is purged ~15 days after last modification).
#
#SBATCH --job-name=fastpath-fast-dev
##SBATCH --partition=<your-partition>   # set for your cluster
##SBATCH --account=<your-account>
##SBATCH --qos=<your-qos>
##SBATCH --nodelist=<node>   # we pinned one L40S node so all runs share a machine
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=62G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$PROJECT"
mkdir -p logs
export UV_HTTP_TIMEOUT=300
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export UV_CACHE_DIR=${UV_CACHE_DIR:-$HOME/.cache/uv}
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$HOME/venvs/omni-embed}"   # shared NFS venv, same path on every node
export UV_LINK_MODE=copy

# Auto-copy: on any exit (success, failure, wall-limit SIGTERM) copy the run dirs written by THIS job to $BACKUP_DIR (default ~/fastpath-backup)/results/
# (run dirs are already timestamped: <YYYYMMDD-HHMMSS>-<pipeline>-...) and the job log to $BACKUP_DIR (default ~/fastpath-backup)/logs/<job>-<id>-<timestamp>.out.
# /scratch is node-local and purged ~15 days after last modification.
JOB_TAG="${SLURM_JOB_ID:-local}-$(date +%Y%m%d-%H%M%S)"
MARKER="$(mkdir -p "$PROJECT/logs"; mktemp "$PROJECT/logs/.marker-XXXXXX")"
copy_results() {
  set +e
  local dest="${BACKUP_DIR:-$HOME/fastpath-backup}/results" ldest="${BACKUP_DIR:-$HOME/fastpath-backup}/logs" n=0
  mkdir -p "$dest" "$ldest"
  while IFS= read -r d; do
    rsync -a "$d" "$dest/" && n=$((n + 1))
  done < <(find "$PROJECT/results" -mindepth 1 -maxdepth 1 -type d -newer "$MARKER" ! -name '_*')
  [ -d "$PROJECT/results/_cache" ] && rsync -a "$PROJECT/results/_cache" "$dest/"   # baseline reference embeddings (small)
  [ -n "${SLURM_JOB_ID:-}" ] && cp -f "$PROJECT/logs/fastpath-fast-dev-${SLURM_JOB_ID}.out" "$ldest/fast-dev-$JOB_TAG.out" 2>/dev/null
  echo "copied $n run dir(s) to $dest; log to $ldest/fast-dev-$JOB_TAG.out"
  rm -f "$MARKER"
}
trap copy_results EXIT
trap 'exit 143' TERM INT

CONFIGS="${CONFIGS:-configs/bench/fast_lean_dev.yaml configs/bench/fast_fa2_dev.yaml configs/bench/fast_overlap_dev.yaml}"
BASELINE=configs/bench/baseline_dev.yaml
for cfg in $BASELINE $CONFIGS; do
  [ -f "$cfg" ] || { echo "config not found: $cfg" >&2; exit 2; }
done

echo "job ${SLURM_JOB_ID:-local} on $(hostname) at $(date); branch $(git rev-parse --abbrev-ref HEAD) @ $(git rev-parse --short HEAD)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}  cpus=$(nproc)"
nvidia-smi --query-gpu=index,name,driver_version,memory.used --format=csv,noheader
uv run --frozen python scripts/check_env.py
uv run --frozen python scripts/download_dataset.py --tier dev --verify-only

extra=()
base_extra=()
if [ "${SMOKE:-0}" = 1 ]; then
  extra+=(--plumbing-only --set workload.limit=4 --set repeats=1 --set stage_repeats=1 --set warmup=1)
  echo "SMOKE mode: results are not of record"
fi
if [ "${SMOKE:-0}" != 1 ] && [ "${BASELINE_FULL:-0}" != 1 ]; then
  base_extra+=(--set repeats=1 --set stage_repeats=0 --set warmup=0)
fi
# shellcheck disable=SC2206
extra+=(${BENCH_ARGS:-})

echo "== baseline (reference embeddings)  $(date +%T)"
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader || true
uv run --frozen python -m benchmark.run --config "$BASELINE" "${base_extra[@]}" "${extra[@]}"

for cfg in $CONFIGS; do
  echo "== $cfg  $(date +%T)"
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader || true
  uv run --frozen python -m benchmark.run --config "$cfg" "${extra[@]}"
done
echo "all done $(date)"
echo "compare: uv run python -m benchmark.compare <baseline_run_dir> <fast_run_dir>   (run dirs listed above as 'wrote ...')"
