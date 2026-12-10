#!/bin/bash
# Dev-tier runs of the GPU-preprocessing / fused-ops variants vs the existing node-a baseline, single GPU, node-a.
# Needs the dev video baseline reference embeddings (results/_cache, written by job 66737 on node-a).
#
# Usage:   sbatch scripts/slurm/dev_gpupre.sbatch        (copy of scripts/slurm/dev_gpupre.sbatch)
# Steps (a failed step is logged, the next one still runs; exit code = number of failed steps):
#   1 fast_gpupre_dev          fa2 + 2 workers + GPU preprocessing
#   2 fast_fused_dev           fa2 + 2 workers + fused ops
#   3 fast_gpupre_fused_dev    both, 3 workers
#   4 fast_gpupre_fused_dev    both, 4 workers   (--set pipeline_args.fast.overlap.workers=4)
#   5 fast_gpupre_fused_dev    both, 2 workers
# Compare each against results/20261115-220040-baseline-single_gpu_baseline-6eab0f6 (node-a baseline) and
# results/20261116-022048-fast-... (fast_overlap_dev, 0.279 videos/s, dev job 66737).
# Env knobs: SMOKE=1 (4 videos, plumbing-only), STEPS="1 3" (subset).
# ESTIMATE (UNVERIFIED), from the 12-video smoke (fast_overlap 0.287, gpupre 0.439, fused 0.316, both 0.491 videos/s):
#   dev 146 videos x 5 passes: step 1 ~28 min, 2 ~40 min, 3 ~26 min, 4 ~26 min, 5 ~28 min, + loads/compile ~15 min => ~2.7 h. Limit 5 h.
# Results, reference cache and the log are copied to $BACKUP_DIR (default ~/fastpath-backup) on exit.
#
#SBATCH --job-name=fastpath-dev-gpupre
##SBATCH --partition=<your-partition>   # set for your cluster
##SBATCH --account=<your-account>
##SBATCH --qos=<your-qos>
##SBATCH --nodelist=<node>   # we pinned one L40S node so all runs share a machine
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=62G
#SBATCH --time=05:00:00
#SBATCH --output=logs/%x-%j.out

set -uo pipefail
PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$PROJECT"
mkdir -p logs
export UV_HTTP_TIMEOUT=300
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export UV_CACHE_DIR=${UV_CACHE_DIR:-$HOME/.cache/uv}
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$HOME/venvs/omni-embed}"   # shared NFS venv, same path on every node
export UV_LINK_MODE=copy

JOB_TAG="${SLURM_JOB_ID:-local}-$(date +%Y%m%d-%H%M%S)"
MARKER="$(mkdir -p "$PROJECT/logs"; mktemp "$PROJECT/logs/.marker-XXXXXX")"
copy_results() {
  set +e
  local dest="${BACKUP_DIR:-$HOME/fastpath-backup}/results" ldest="${BACKUP_DIR:-$HOME/fastpath-backup}/logs" n=0
  mkdir -p "$dest" "$ldest"
  while IFS= read -r d; do
    rsync -a "$d" "$dest/" && n=$((n + 1))
  done < <(find "$PROJECT/results" -mindepth 1 -maxdepth 1 -type d -newer "$MARKER" ! -name '_*')
  [ -d "$PROJECT/results/_cache" ] && rsync -a "$PROJECT/results/_cache" "$dest/"
  [ -n "${SLURM_JOB_ID:-}" ] && cp -f "$PROJECT/logs/fastpath-dev-gpupre-${SLURM_JOB_ID}.out" "$ldest/dev-gpupre-$JOB_TAG.out" 2>/dev/null
  echo "copied $n run dir(s) to $dest; log to $ldest/dev-gpupre-$JOB_TAG.out"
  rm -f "$MARKER"
}
trap copy_results EXIT
trap 'exit 143' TERM INT

echo "job ${SLURM_JOB_ID:-local} on $(hostname) at $(date); branch $(git rev-parse --abbrev-ref HEAD) @ $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=index,name,driver_version,memory.used --format=csv,noheader
uv run --frozen python scripts/check_env.py || exit 2
uv run --frozen python scripts/download_dataset.py --tier dev --verify-only || exit 2
ls results/_cache/ref_embeddings/57a8cf9d8b962290.npz >/dev/null || { echo "dev video reference embeddings missing" >&2; exit 2; }

RUN="uv run --frozen python -m benchmark.run"
smoke=()
if [ "${SMOKE:-0}" = 1 ]; then
  smoke=(--plumbing-only --set workload.limit=4 --set repeats=1 --set stage_repeats=1 --set warmup=1)
  echo "SMOKE mode: results are not of record"
fi

fails=0
step() {   # step <n> <label> <cmd...>
  local n="$1" label="$2"; shift 2
  case " ${STEPS:-1 2 3 4 5} " in *" $n "*) ;; *) return 0 ;; esac
  echo "== step $n: $label  $(date +%T)"
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader || true
  if "$@"; then echo "== step $n ok  $(date +%T)"; else echo "== step $n FAILED (exit $?)  $(date +%T)"; fails=$((fails + 1)); fi
}

step 1 "fast_gpupre_dev" $RUN --config configs/bench/fast_gpupre_dev.yaml "${smoke[@]}"
step 2 "fast_fused_dev" $RUN --config configs/bench/fast_fused_dev.yaml "${smoke[@]}"
step 3 "fast_gpupre_fused_dev (3 workers)" $RUN --config configs/bench/fast_gpupre_fused_dev.yaml "${smoke[@]}"
step 4 "fast_gpupre_fused_dev (4 workers)" $RUN --config configs/bench/fast_gpupre_fused_dev.yaml --set pipeline_args.fast.overlap.workers=4 "${smoke[@]}"
step 5 "fast_gpupre_fused_dev (2 workers)" $RUN --config configs/bench/fast_gpupre_fused_dev.yaml --set pipeline_args.fast.overlap.workers=2 "${smoke[@]}"

echo "all done $(date); failed steps: $fails"
echo "compare: uv run python -m benchmark.compare results/20261115-220040-baseline-single_gpu_baseline-6eab0f6 <run_dir>"
exit "$fails"
