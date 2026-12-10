#!/bin/bash
# Regenerate the dev reference embeddings (results/_cache/ref_embeddings/<key>.npz; purged on node-a 2026-11-26)
# with one baseline dev pass (frozen baseline, same manifest/processor settings => same cache key), then score
# finished runs against it offline (scripts/cosine_vs_ref.py). Runs to score: RUNS="dir1 dir2" (results/ names); REF_KEY overrides the cache key.
# Usage: sbatch --export=ALL,RUNS="..." scripts/slurm/dev_ref.sbatch
#SBATCH --job-name=fastpath-devref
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
JOB=${SLURM_JOB_ID:-x}
MARKER="$(mkdir -p "$PROJECT/logs"; mktemp "$PROJECT/logs/.marker-XXXXXX")"
trap 'find results -mindepth 1 -maxdepth 1 -type d -newer "$MARKER" ! -name "_*" -exec rsync -a {} "${BACKUP_DIR:-$HOME/fastpath-backup}/results/" \; ; mkdir -p "${BACKUP_DIR:-$HOME/fastpath-backup}/results/_diag"; cp -f results/_diag/${JOB}-* "${BACKUP_DIR:-$HOME/fastpath-backup}/results/_diag/" 2>/dev/null; cp -f "logs/fastpath-devref-${JOB}.out" "${BACKUP_DIR:-$HOME/fastpath-backup}/logs/" 2>/dev/null; rm -f "$MARKER"' EXIT
echo "job $JOB on $(hostname) at $(date); $(git rev-parse --abbrev-ref HEAD) @ $(git rev-parse --short HEAD)"
echo "== baseline dev, 1 pass $(date +%T)"
uv run --frozen python -m benchmark.run --config configs/bench/baseline_dev.yaml \
  --set warmup=0 --set repeats=1 --set stage_repeats=0 || exit 1
REF=results/_cache/ref_embeddings/${REF_KEY:-57a8cf9d8b962290}.npz  # dev video key (quality.ref_cache_key)
grep -o '"reference": "[^"]*"' "$(ls -td results/*-baseline-single_gpu_baseline-* | head -1)/metrics.json"
[ -f "$REF" ] || { echo "reference $REF not written"; exit 1; }
echo "reference: $REF ($(date -r "$REF"))"
[ -n "${RUNS:-}" ] || exit 0
dirs=(); for r in $RUNS; do [ -d "results/$r" ] && dirs+=("results/$r") || echo "missing results/$r"; done
uv run --frozen python scripts/cosine_vs_ref.py --ref "$REF" "${dirs[@]}" \
  --out "results/_diag/${JOB}-cosine_vs_ref.json"
echo "done $(date)"
