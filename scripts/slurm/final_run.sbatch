#!/bin/bash
# FINAL RUN (6 h box), single GPU, node-a: everything left, ordered by priority, with a time guard.
# Needs on node-a: model dir, dataset/dev + dataset/full, results/_cache with the dev (57a8...) and full (3aca...) video references.
#
# Usage:   sbatch scripts/slurm/final_run.sbatch        (copy of scripts/slurm/final_run.sbatch)
# Steps (est. minutes are ESTIMATES (UNVERIFIED) from smoke rates; a step is SKIPPED if it would not finish before
# LIMIT_MIN - 8 min; a failed step does not stop the next; exit code = number of failed steps):
#   A  30  dev  gpupre+fused, 3 workers, protocol of record (N=3)       -> cosine gate on all 146 videos
#   B 150  FULL gpupre+fused, 3 workers, N=2                            -> headline full-tier number, cosine, retrieval
#   C1 25  dev  gpupre only, 2 workers, N=2                             -> ablation
#   C2 35  dev  fused only, 2 workers, N=2                              -> ablation
#   D1 22  dev  gpupre+fused, video.fps=1, N=2                          -> token budget on top (retrieval vs corrected baseline)
#   D2 18  dev  gpupre+fused, video.fps=0.5, N=2
#   E  28  dev  gpupre+fused, 4 workers, N=2                            -> worker sweep (3 = step A, 2 = job 66737-style)
#   G  14  dev  per-layer retrieval ablation (scripts/layer_ablation.py)  -> can the LLM stack be truncated?
#   F  20  FULL audio baseline, 1 pass                                  -> corrected full-tier audio retrieval
# All runs also write embeddings.npz in their run dir (per-video cosine / debugging).
# Env knobs: SMOKE=1 (4 videos, plumbing-only, no guard skips), STEPS="A B" (subset), LIMIT_MIN=350 (guard budget).
# Results, reference cache and the log are copied to $BACKUP_DIR (default ~/fastpath-backup) on exit.
#
#SBATCH --job-name=fastpath-final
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

set -uo pipefail
PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$PROJECT"
mkdir -p logs
export UV_HTTP_TIMEOUT=300
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export UV_CACHE_DIR=${UV_CACHE_DIR:-$HOME/.cache/uv}
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$HOME/venvs/omni-embed}"   # shared NFS venv, same path on every node
export UV_LINK_MODE=copy
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$HOME/.cache/torchinductor}              # reuse compiled fused kernels across steps
LIMIT_MIN="${LIMIT_MIN:-350}"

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
  [ -d "$PROJECT/results/_layer_ablation" ] && rsync -a "$PROJECT/results/_layer_ablation" "$dest/"
  [ -n "${SLURM_JOB_ID:-}" ] && cp -f "$PROJECT/logs/fastpath-final-${SLURM_JOB_ID}.out" "$ldest/final-$JOB_TAG.out" 2>/dev/null
  echo "copied $n run dir(s) to $dest; log to $ldest/final-$JOB_TAG.out"
  rm -f "$MARKER"
}
trap copy_results EXIT
trap 'exit 143' TERM INT

echo "job ${SLURM_JOB_ID:-local} on $(hostname) at $(date); branch $(git rev-parse --abbrev-ref HEAD) @ $(git rev-parse --short HEAD); LIMIT_MIN=$LIMIT_MIN"
nvidia-smi --query-gpu=index,name,driver_version,memory.used --format=csv,noheader
uv run --frozen python scripts/check_env.py || exit 2
uv run --frozen python scripts/download_dataset.py --tier dev --verify-only || exit 2
uv run --frozen python scripts/download_dataset.py --tier full --verify-only || exit 2
for k in 57a8cf9d8b962290 3aca4b38c0c7313a; do
  [ -f "results/_cache/ref_embeddings/$k.npz" ] || { echo "reference $k missing" >&2; exit 2; }
done

RUN="uv run --frozen python -m benchmark.run"
smoke=()
if [ "${SMOKE:-0}" = 1 ]; then
  smoke=(--plumbing-only --set workload.limit=4 --set repeats=1 --set stage_repeats=1 --set warmup=1)
  echo "SMOKE mode: results are not of record"
fi
N2=(--set repeats=2)
[ "${SMOKE:-0}" = 1 ] && N2=()

fails=0
step() {   # step <id> <est_min> <label> <cmd...>
  local id="$1" est="$2" label="$3"; shift 3
  case " ${STEPS:-A B C1 C2 D1 D2 E G F} " in *" $id "*) ;; *) return 0 ;; esac
  local remain=$(( LIMIT_MIN * 60 - SECONDS - 480 ))
  if [ "${SMOKE:-0}" != 1 ] && [ $(( est * 60 )) -gt "$remain" ]; then
    echo "== step $id SKIPPED (needs ~${est} min, $(( remain / 60 )) min left)  $(date +%T)"; return 0
  fi
  echo "== step $id: $label  (est ${est} min, $(( remain / 60 )) min left)  $(date +%T)"
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader || true
  if "$@"; then echo "== step $id ok  $(date +%T)"; else echo "== step $id FAILED (exit $?)  $(date +%T)"; fails=$((fails + 1)); fi
}

GF=configs/bench/fast_gpupre_fused_dev.yaml
step A  30  "dev gpupre+fused w3 (N=3)"  $RUN --config $GF "${smoke[@]}"
step B 150  "FULL gpupre+fused w3 (N=2)" $RUN --config configs/bench/fast_gpupre_fused_full.yaml "${N2[@]}" "${smoke[@]}"
step C1 25  "dev gpupre only w2"         $RUN --config configs/bench/fast_gpupre_dev.yaml "${N2[@]}" "${smoke[@]}"
step C2 35  "dev fused only w2"          $RUN --config configs/bench/fast_fused_dev.yaml "${N2[@]}" "${smoke[@]}"
step D1 22  "dev gpupre+fused fps1"      $RUN --config $GF --set video.fps=1 "${N2[@]}" "${smoke[@]}"
step D2 18  "dev gpupre+fused fps0.5"    $RUN --config $GF --set video.fps=0.5 "${N2[@]}" "${smoke[@]}"
step E  28  "dev gpupre+fused w4"        $RUN --config $GF --set pipeline_args.fast.overlap.workers=4 "${N2[@]}" "${smoke[@]}"
g_args=(); [ "${SMOKE:-0}" = 1 ] && g_args=(--limit 4)
step G  14  "dev layer ablation"          uv run --frozen python scripts/layer_ablation.py --config configs/bench/fast_gpupre_dev.yaml "${g_args[@]}"
if [ "${SMOKE:-0}" = 1 ]; then f_args=(); else f_args=(--set repeats=1 --set stage_repeats=0 --set warmup=0); fi
step F  20  "FULL audio baseline (1 pass)" $RUN --config configs/bench/baseline_full.yaml --set workload.modality=audio "${f_args[@]}" "${smoke[@]}"

echo "all done $(date); failed steps: $fails; elapsed $((SECONDS / 60)) min"
echo "compare: uv run python -m benchmark.compare <baseline_run_dir> <run_dir>"
echo "  dev baseline  = results/20261115-220040-baseline-single_gpu_baseline-6eab0f6"
echo "  full baseline = results/20261116-042624-baseline-single_gpu_baseline-609f216"
exit "$fails"
