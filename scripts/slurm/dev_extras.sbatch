#!/bin/bash
# Dev-tier follow-up batch, single GPU, node-a (model + dataset + results on node-a's node-local /scratch; venv = shared ~/venvs/omni-embed).
# Purpose: (a) isolate flash-attn from grouped-sdpa ViT attention, (b) nsys profile of fast_overlap, (c) re-run the retrieval
# numbers that were corrupted by padded query batches: audio, budget variants, audio+video-separate.
#
# Usage:   sbatch scripts/slurm/dev_extras.sbatch        (copy of scripts/slurm/dev_extras.sbatch)
# Steps, cheapest first; a failed step is logged and the next one still runs (final exit code = number of failed steps):
#   1 nsys profile, fast_overlap_dev, 10 videos         -> results/_profiles/fast_overlap10.nsys-rep (+ metrics dir)
#   2 baseline_dev, modality=audio                       (writes the audio reference embeddings; 1 timed pass)
#   3 fast_vit_dev                                       (sdpa + grouped ViT attention, no flash-attn)
#   4 budget_fps05  5 budget_px32  6 budget_fps1         (video, dev; compare against the baseline video reference)
#   7 baseline_dev, modality=audio_video_separate        (1 timed pass)
# Env knobs: SMOKE=1 (4 videos, plumbing-only, no references written; profile step skipped), STEPS="1 3" (subset),
#            BASELINE_PASSES=full (steps 2 and 7 use the normal 5-pass protocol instead of 1 pass; ~+2 h).
# ESTIMATE (UNVERIFIED), scaled from node-a dev rates (baseline 1050 s/pass, fast_overlap 524 s/pass, old budget speedups):
#   1 ~15 min; 2 ~5 min; 3 ~85 min; 4 ~35 min; 5 ~60 min; 6 ~60 min; 7 ~25 min (1 pass); + model loads/queries ~15 min => ~5 h. Limit 9 h.
# Results, reference cache, profiles and the log are copied to $BACKUP_DIR (default ~/fastpath-backup) on exit.
#
#SBATCH --job-name=fastpath-dev-extras
##SBATCH --partition=<your-partition>   # set for your cluster
##SBATCH --account=<your-account>
##SBATCH --qos=<your-qos>
##SBATCH --nodelist=<node>   # we pinned one L40S node so all runs share a machine
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=62G
#SBATCH --time=09:00:00
#SBATCH --output=logs/%x-%j.out

set -uo pipefail
PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$PROJECT"
mkdir -p logs results/_profiles
export UV_HTTP_TIMEOUT=300
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export UV_CACHE_DIR=${UV_CACHE_DIR:-$HOME/.cache/uv}
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$HOME/venvs/omni-embed}"   # shared NFS venv, same path on every node
export UV_LINK_MODE=copy

# Auto-copy on any exit: run dirs written by THIS job, reference cache, profiles, log -> $BACKUP_DIR (default ~/fastpath-backup)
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
  [ -d "$PROJECT/results/_profiles" ] && rsync -a "$PROJECT/results/_profiles" "$dest/"
  [ -n "${SLURM_JOB_ID:-}" ] && cp -f "$PROJECT/logs/fastpath-dev-extras-${SLURM_JOB_ID}.out" "$ldest/dev-extras-$JOB_TAG.out" 2>/dev/null
  echo "copied $n run dir(s) to $dest; log to $ldest/dev-extras-$JOB_TAG.out"
  rm -f "$MARKER"
}
trap copy_results EXIT
trap 'exit 143' TERM INT

echo "job ${SLURM_JOB_ID:-local} on $(hostname) at $(date); branch $(git rev-parse --abbrev-ref HEAD) @ $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=index,name,driver_version,memory.used --format=csv,noheader
uv run --frozen python scripts/check_env.py || exit 2
uv run --frozen python scripts/download_dataset.py --tier dev --verify-only || exit 2

RUN="uv run --frozen python -m benchmark.run"
smoke=()
if [ "${SMOKE:-0}" = 1 ]; then
  smoke=(--plumbing-only --set workload.limit=4 --set repeats=1 --set stage_repeats=1 --set warmup=1)
  echo "SMOKE mode: results are not of record"
fi
one_pass=()
if [ "${BASELINE_PASSES:-1}" != full ] && [ "${SMOKE:-0}" != 1 ]; then
  one_pass=(--set repeats=1 --set stage_repeats=0 --set warmup=0)
fi

fails=0
step() {   # step <n> <label> <cmd...>
  local n="$1" label="$2"; shift 2
  case " ${STEPS:-1 2 3 4 5 6 7} " in *" $n "*) ;; *) return 0 ;; esac
  echo "== step $n: $label  $(date +%T)"
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader || true
  if "$@"; then echo "== step $n ok  $(date +%T)"; else echo "== step $n FAILED (exit $?)  $(date +%T)"; fails=$((fails + 1)); fi
}

if [ "${SMOKE:-0}" != 1 ]; then
  step 1 "nsys profile fast_overlap (10 videos)" \
    nsys profile -o results/_profiles/fast_overlap10 --force-overwrite true --trace=cuda,nvtx,osrt \
      --capture-range=cudaProfilerApi --capture-range-end=stop \
      $RUN --config configs/bench/fast_overlap_dev.yaml --profile --set workload.limit=10
fi
step 2 "baseline audio (reference)" $RUN --config configs/bench/baseline_dev.yaml --set workload.modality=audio "${one_pass[@]}" "${smoke[@]}"
step 3 "fast_vit_dev" $RUN --config configs/bench/fast_vit_dev.yaml "${smoke[@]}"
step 4 "budget_fps05" $RUN --config configs/bench/budget_fps05.yaml "${smoke[@]}"
step 5 "budget_px32" $RUN --config configs/bench/budget_px32.yaml "${smoke[@]}"
step 6 "budget_fps1" $RUN --config configs/bench/budget_fps1.yaml "${smoke[@]}"
step 7 "baseline audio_video_separate" $RUN --config configs/bench/baseline_dev.yaml --set workload.modality=audio_video_separate "${one_pass[@]}" "${smoke[@]}"

echo "all done $(date); failed steps: $fails"
echo "compare: uv run python -m benchmark.compare <baseline_run_dir> <variant_run_dir>  (results/20261115-220040-baseline-single_gpu_baseline-6eab0f6 is the node-a video baseline)"
exit "$fails"
