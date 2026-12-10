#!/bin/bash
# MEASURE ViT (final eval, plan 1, Phase 1): size Track A and the motion-vector signal. Single GPU, node-a.
# Needs on node-a: model dir, dataset/dev + dataset/full, results/_cache with the dev video reference (57a8...).
#
# Usage:   SMOKE=1 sbatch scripts/slurm/measure_vit.sbatch      (4 videos per step, plumbing only)
#          sbatch scripts/slurm/measure_vit.sbatch
# Steps (est. minutes are ESTIMATES (UNVERIFIED); a step is SKIPPED if it would not finish before LIMIT_MIN - 8 min;
# a failed step does not stop the next; exit code = number of failed steps). M1-M5 outputs are DIAGNOSTIC
# (results/_diag/<job>-<name>.json, never quoted as throughput); M6 is a normal benchmark run.
#   M1 25  nsys profile, dev fast_gpupre_fused, 20 videos -> per-stage kernel classes + idle gaps (nsys_breakdown.py)
#   M2 20  gpu_only_time.py, 20 dev videos, fused_ops on, then off  -> GPU-only s/video, SM clock, power, throttle
#   M3  5  matmul_bench.py at the M2 (fused on) median shapes       -> bf16 vs FP8, packed vs separate
#   M4 15  codec_profile.py on full.jsonl (CPU)                      -> codecs, B-frames, GOP, keyframe patches
#   M5 10  mv_probe.py on the first 5 dev videos (CPU)               -> MV coverage, inf share, export overhead
#   M6 56  dev fast_gpupre_fused, 4x4 and 8x2 (workers x decode threads), overlap.depth=16, N=2 each (exact)
# Env knobs: SMOKE=1, STEPS="M1 M2" (subset), LIMIT_MIN=170 (guard budget).
# Results (run dirs + results/_diag) and the log are copied to $BACKUP_DIR (default ~/fastpath-backup) on exit.
#
#SBATCH --job-name=fastpath-measure
##SBATCH --partition=<your-partition>   # set for your cluster
##SBATCH --account=<your-account>
##SBATCH --qos=<your-qos>
##SBATCH --nodelist=<node>   # we pinned one L40S node so all runs share a machine
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=62G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out

set -uo pipefail
PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$PROJECT"
mkdir -p logs results/_diag results/_profiles
export UV_HTTP_TIMEOUT=300
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export UV_CACHE_DIR=${UV_CACHE_DIR:-$HOME/.cache/uv}
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$HOME/venvs/omni-embed}"   # shared NFS venv, same path on every node
export UV_LINK_MODE=copy
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$HOME/.cache/torchinductor}              # reuse compiled fused kernels across steps
LIMIT_MIN="${LIMIT_MIN:-170}"

TAG="${SLURM_JOB_ID:-local}"
JOB_TAG="$TAG-$(date +%Y%m%d-%H%M%S)"
DIAG="results/_diag/$TAG"
MARKER="$(mkdir -p "$PROJECT/logs"; mktemp "$PROJECT/logs/.marker-XXXXXX")"
copy_results() {
  set +e
  local dest="${BACKUP_DIR:-$HOME/fastpath-backup}/results" ldest="${BACKUP_DIR:-$HOME/fastpath-backup}/logs" n=0
  mkdir -p "$dest/_diag" "$ldest"
  while IFS= read -r d; do
    rsync -a "$d" "$dest/" && n=$((n + 1))
  done < <(find "$PROJECT/results" -mindepth 1 -maxdepth 1 -type d -newer "$MARKER" ! -name '_*')
  rsync -a "$PROJECT/results/_diag/" "$dest/_diag/"
  [ -n "${SLURM_JOB_ID:-}" ] && cp -f "$PROJECT/logs/fastpath-measure-${SLURM_JOB_ID}.out" "$ldest/measure-$JOB_TAG.out" 2>/dev/null
  echo "copied $n run dir(s) and results/_diag to $dest; log to $ldest/measure-$JOB_TAG.out"
  rm -f "$MARKER"
}
trap copy_results EXIT
trap 'exit 143' TERM INT

echo "job ${SLURM_JOB_ID:-local} on $(hostname) at $(date); branch $(git rev-parse --abbrev-ref HEAD) @ $(git rev-parse --short HEAD); LIMIT_MIN=$LIMIT_MIN"
nvidia-smi --query-gpu=index,name,driver_version,memory.used,power.limit --format=csv,noheader
nsys --version || echo "nsys missing: M1 will fail"
ffprobe -version | head -1 || echo "ffprobe missing: M4 will fail"
uv run --frozen python scripts/check_env.py || exit 2
uv run --frozen python scripts/download_dataset.py --tier dev --verify-only || exit 2
uv run --frozen python scripts/download_dataset.py --tier full --verify-only || exit 2
[ -f "results/_cache/ref_embeddings/57a8cf9d8b962290.npz" ] || { echo "dev reference 57a8cf9d8b962290 missing" >&2; exit 2; }

PY="uv run --frozen python"
RUN="$PY -m benchmark.run"
GF=configs/bench/fast_gpupre_fused_dev.yaml
if [ "${SMOKE:-0}" = 1 ]; then
  echo "SMOKE mode: results are not of record"
  smoke=(--plumbing-only --set workload.limit=4 --set repeats=1 --set stage_repeats=1 --set warmup=1)
  N20=4; NCODEC=(--limit 4 --pict-sample 2); NMV=2; N2=()
else
  smoke=(); N20=20; NCODEC=(--pict-sample 30); NMV=5; N2=(--set repeats=2)
fi

fails=0
step() {   # step <id> <est_min> <label> <cmd...>
  local id="$1" est="$2" label="$3"; shift 3
  case " ${STEPS:-M1 M2 M3 M4 M5 M6} " in *" $id "*) ;; *) return 0 ;; esac
  local remain=$(( LIMIT_MIN * 60 - SECONDS - 480 ))
  if [ "${SMOKE:-0}" != 1 ] && [ $(( est * 60 )) -gt "$remain" ]; then
    echo "== step $id SKIPPED (needs ~${est} min, $(( remain / 60 )) min left)  $(date +%T)"; return 0
  fi
  echo "== step $id: $label  (est ${est} min, $(( remain / 60 )) min left)  $(date +%T)"
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader || true
  if "$@"; then echo "== step $id ok  $(date +%T)"; else echo "== step $id FAILED (exit $?)  $(date +%T)"; fails=$((fails + 1)); fi
}

m1() {
  local rep="results/_profiles/$TAG-m1"
  nsys profile -o "$rep" --force-overwrite true --trace=cuda,nvtx,osrt \
    --capture-range=cudaProfilerApi --capture-range-end=stop \
    $RUN --config $GF --profile --set workload.limit=$N20 || return 1
  nsys export --type sqlite --force-overwrite true -o "$rep.sqlite" "$rep.nsys-rep" || return 1
  $PY scripts/nsys_breakdown.py "$rep.sqlite" --out "$DIAG-nsys_breakdown.json" || return 1
  nsys stats --report nvtx_gpu_proj_sum,cuda_gpu_kern_sum --format csv --output "$DIAG-nsys_stats" "$rep.sqlite" || true
}
m2() {
  $PY scripts/gpu_only_time.py --config $GF --limit $N20 --repeats 2 --out "$DIAG-gpu_only_fused.json" || return 1
  $PY scripts/gpu_only_time.py --config $GF --limit $N20 --repeats 2 --out "$DIAG-gpu_only_unfused.json" \
    --set pipeline_args.fast.fused_ops=false
}

step M1 25 "nsys profile dev gpupre+fused ($N20 videos)" m1
step M2 20 "GPU-only time, fused on/off ($N20 videos)"   m2
step M3  5 "matmul bf16/FP8 at M2 shapes"               $PY scripts/matmul_bench.py --from-diag "$DIAG-gpu_only_fused.json" --out "$DIAG-matmul.json"
step M4 15 "codec profile full tier (CPU)"              $PY scripts/codec_profile.py --manifest data_manifests/full.jsonl --dataset-dir dataset/full --jobs 16 "${NCODEC[@]}" --out "$DIAG-codec_full.json"
step M5 10 "MV probe, first $NMV dev videos (CPU)"      $PY scripts/mv_probe.py --manifest data_manifests/dev.jsonl --dataset-dir dataset/dev --limit $NMV --jobs $NMV --out "$DIAG-mv_probe.json"
m6() {
  local ov=pipeline_args.fast.overlap rc=0
  $RUN --config $GF --set $ov.workers=4 --set $ov.torchcodec_threads=4 --set $ov.depth=16 "${N2[@]}" "${smoke[@]}" || rc=1
  $RUN --config $GF --set $ov.workers=8 --set $ov.torchcodec_threads=2 --set $ov.depth=16 "${N2[@]}" "${smoke[@]}" || rc=1
  return $rc
}
step M6 56 "dev gpupre+fused 4x4 then 8x2 (depth 16, N=2)" m6

echo "all done $(date); failed steps: $fails; elapsed $((SECONDS / 60)) min"
echo "diagnostics: $DIAG-*.json   compare M6 runs: uv run python -m benchmark.compare <4x4 run dir> <8x2 run dir>"
exit "$fails"
