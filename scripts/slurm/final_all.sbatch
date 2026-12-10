#!/bin/bash
# FINAL EVALUATION, plan items 3 (pruning / fps arms) and 4 (card recipe vs exact final vs lossy final) in ONE job on
# one L40S on node-a. GPU time is billed per hour:
# no repeated passes beyond the protocol, results synced to $BACKUP_DIR (default ~/fastpath-backup) after every step, so a late crash loses nothing.
#
# Usage:   sbatch scripts/slurm/final_all.sbatch
# Review:  DRY_RUN=1 bash scripts/slurm/final_all.sbatch      (prints every command, fakes run dirs, writes nothing in
#          the repo; the "min left" column is a projected timeline from the per-step estimates)
#
# Order (est. minutes are ESTIMATES, UNVERIFIED; basis in the task-6 report):
#   G0  check_env, dataset verify (dev, full), check_prune.py (a)-(d) on the FP8 config at fps/match 2/1, 1/0.5,
#       0.5/0.25, and (e) (pruned-ViT whole-temporal-patch gate) on the bf16 packed+Sage config (4 dev videos)
#                                                                                                  GATE: any failure exits
#   G1  4-video MV cache (full manifest), then a 4-video smoke of every full-tier arm and the two AV rows, quality
#       off except the Ppix smoke (quality on: query-embedding save path)                       GATE: any failure exits
#   H   full tier, warm-up 1 + N=3, stage 0: H1 card recipe (baseline + FA2; writes the FULL reference, runs first),
#       H2 exact final, H3 lossy final (= F2, the item-3 base)
#   MV  full-tier MV cache (results/_cache/mv-<job>, --jobs 6 --threads 2) in the background (default after H,
#       MV_START=after_g1 for right after G1)
#   P   full tier, one pass each (warm-up 0, N=1, stage 0): F1 Ppix Prand Ppost F05 S1 (primary pairs complete),
#       F025 S05 Epost Plen, then Pmv: wait for the MV cache with a deadline (killed when the time left drops below
#       Pmv + D + AV: Pmv skip_mv_timeout), pre-flight (916 npz, no mv_probe error, npz shape = budget_tokens grid;
#       logs unreadable/capped), else Pmv skip_preflight
#   D   dev tier, warm-up 1 + N=3 + stage 1: card recipe FA2 (writes the DEV reference, runs first), exact, lossy;
#       then dev speed warm-up 1 + N=2 + stage 1: F1, F05, Ppix, Epost, S1
#   H1 / dH1 / avH1 failing = reference NOT written: loud WARNING line + a `WARN-<arm>` row in the runs TSV
#   AV  dev, audio_video_separate, warm-up 1 + N=1: card recipe FA2, lossy final
#   B   paired_bootstrap.py, one call per pair (a failure loses one pair): --equal-tokens checks (non-fatal),
#       primary pairs alpha 0.0125, descriptive 0.05; H2/H3 vs H1 with --own-queries (baseline vs fast query path)
# After the gates a failing step is logged (rc in the runs TSV) and the job continues; exit 1 if any step failed.
# Every step logs "== <step> <start|end> ... <time>"; results/_diag/<job>-gpu_util.csv is sliced by those lines.
# Run dirs: results/_diag/<job>-runs.tsv (arm, run_dir, rc, start, end).
#
# Env knobs: DRY_RUN=1; STEPS="G0 G1 H P D AV B" (subset); LIMIT_MIN=1440 (= --time 24 h; time guard: a step is
#   skipped when its estimate does not fit before LIMIT_MIN - RESERVE_MIN; keep it equal to --time);
#   RESERVE_MIN=20 (kept for B + sync);
#   MV_START=after_h|after_g1; RESUME_TSV=<old runs.tsv> (arms with rc 0 and an existing run dir are reused, not rerun;
#   B also finds them there, e.g. `RESUME_TSV=... STEPS=B` redoes only the bootstrap).
#
#SBATCH --job-name=fastpath-finalall
##SBATCH --partition=<your-partition>   # set for your cluster
##SBATCH --account=<your-account>
##SBATCH --qos=<your-qos>
##SBATCH --nodelist=<node>   # we pinned one L40S node so all runs share a machine
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=62G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out

set -uo pipefail
DRY="${DRY_RUN:-0}"
if [ "$DRY" = 1 ]; then
  PROJECT="${PROJECT:-$(cd "$(dirname "$0")/../.." && pwd)}"
else
  PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"
fi
cd "$PROJECT" || exit 2
export UV_HTTP_TIMEOUT=300 HF_HOME=${HF_HOME:-$HOME/.cache/huggingface} UV_CACHE_DIR=${UV_CACHE_DIR:-$HOME/.cache/uv}
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$HOME/venvs/omni-embed}" UV_LINK_MODE=copy
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$HOME/.cache/torchinductor}
export PYTHONPATH="$HOME/venvs/sage-overlay${PYTHONPATH:+:$PYTHONPATH}"  # SageAttention 2.2.0 sm_89 build (sage_check.sbatch)

JOB="${SLURM_JOB_ID:-local}"
LIMIT_MIN="${LIMIT_MIN:-1440}"   # = --time (the guard reads this, not Slurm)
RESERVE_MIN="${RESERVE_MIN:-20}"
MV_START="${MV_START:-after_h}"
STEPS="${STEPS:-G0 G1 H P D AV B}"
RESUME_TSV="${RESUME_TSV:-}"
LOGNAME_OUT="logs/fastpath-finalall-$JOB.out"
if [ "$DRY" = 1 ]; then
  DIAG_DIR="$(mktemp -d "${TMPDIR:-/tmp}/final_all-dry.XXXXXX")"   # nothing is written in the repo
else
  DIAG_DIR=results/_diag
  mkdir -p "$DIAG_DIR" logs
  MARKER="$(mkdir -p "$PROJECT/logs"; mktemp "$PROJECT/logs/.marker-XXXXXX")"
fi
DIAG="$DIAG_DIR/$JOB"
TSV="$DIAG-runs.tsv"
printf 'arm\trun_dir\trc\tstart\tend\n' > "$TSV"

RUN=(uv run --frozen python -m benchmark.run)
PY=(uv run --frozen python)
FAILS=0
DRY_ELAPSED=0   # DRY_RUN: projected minutes (sum of the estimates)
MV_PID=""
GPU_PID=""
RC=0      # rc of the last benchmark run (exec_bench)
OUT=-     # its run dir

# ---------------------------------------------------------------- helpers
ts() { date +%FT%T; }
say() { echo "== $* $(ts)"; }
want() { case " $STEPS " in *" $1 "*) return 0 ;; esac; return 1; }
elapsed_min() { if [ "$DRY" = 1 ]; then echo "$DRY_ELAPSED"; else echo $((SECONDS / 60)); fi; }
left_min() { echo $((LIMIT_MIN - RESERVE_MIN - $(elapsed_min))); }
fits() { [ "$1" -le "$(left_min)" ]; }
spend() { [ "$DRY" = 1 ] && DRY_ELAPSED=$((DRY_ELAPSED + $1)); return 0; }
show() { printf '+'; printf ' %q' "$@"; printf '\n'; }
run() {   # run <cmd...>: print it under DRY_RUN, else execute it
  if [ "$DRY" = 1 ]; then show "$@"; return 0; fi
  "$@"
}
tsv_add() { printf '%s\t%s\t%s\t%s\t%s\n' "$@" >> "$TSV"; }
tsv_dir() {   # tsv_dir <file> <arm>: run dir of the last rc-0 row for <arm>, or empty
  [ -f "$1" ] || return 0
  awk -F'\t' -v a="$2" '$1 == a && $3 == "0" && $2 != "-" { d = $2 } END { if (d != "") print d }' "$1"
}
resumed_dir() {   # run dir of <arm> in RESUME_TSV when it still exists
  local d
  [ -n "$RESUME_TSV" ] || return 0
  d="$(tsv_dir "$RESUME_TSV" "$1")"
  if [ -n "$d" ] && { [ -d "$d" ] || [ "$DRY" = 1 ]; }; then echo "$d"; fi
}
rundir() {   # run dir of an arm in this job, else in RESUME_TSV; F2 is H3
  local a="$1" d
  [ "$a" = F2 ] && a=H3
  d="$(tsv_dir "$TSV" "$a")"
  [ -n "$d" ] || d="$(resumed_dir "$a")"
  echo "$d"
}

sync_results() {
  if [ "$DRY" = 1 ]; then echo "+ [sync] new run dirs, results/_diag/$JOB-*, results/_cache -> \${BACKUP_DIR:-$HOME/fastpath-backup}/results; $LOGNAME_OUT -> \${BACKUP_DIR:-$HOME/fastpath-backup}/logs"; return 0; fi
  local dest="${BACKUP_DIR:-$HOME/fastpath-backup}/results"
  mkdir -p "$dest/_diag" "${BACKUP_DIR:-$HOME/fastpath-backup}/logs"
  find results -mindepth 1 -maxdepth 1 -type d -newer "$MARKER" ! -name '_*' -exec rsync -a {} "$dest/" \;
  find "$DIAG_DIR" -maxdepth 1 -type f -name "$JOB-*" -exec rsync -a {} "$dest/_diag/" \;
  [ -d results/_cache ] && rsync -a results/_cache "$dest/"   # full + dev references (H1, dH1), MV caches
  cp -f "$LOGNAME_OUT" "${BACKUP_DIR:-$HOME/fastpath-backup}/logs/" 2>/dev/null
  return 0
}
on_exit() {
  local rc=$?
  set +e
  [ -n "$MV_PID" ] && stop_mv_cache
  [ -n "$GPU_PID" ] && kill "$GPU_PID" 2>/dev/null
  sync_results
  [ "$DRY" = 1 ] || rm -f "$MARKER"
  echo "exit rc=$rc after $(elapsed_min) min $(ts)"
}
trap on_exit EXIT
trap 'exit 143' TERM INT

# exec_bench <id> <config> <args...>: one benchmark.run; sets OUT (run dir or -) and RC; appends to the TSV
exec_bench() {
  local id="$1" cfg="$2" start tmp
  shift 2
  start="$(ts)"
  if [ "$DRY" = 1 ]; then
    show "${RUN[@]}" --config "$cfg" "$@"
    OUT="results/DRYRUN-$id"
    RC=0
  else
    tmp="$(mktemp)"
    "${RUN[@]}" --config "$cfg" "$@" | tee "$tmp"
    RC=${PIPESTATUS[0]}
    OUT="$(tail -n 1 "$tmp")"
    rm -f "$tmp"
    if [ "$RC" = 0 ] && [ ! -d "$OUT" ]; then
      echo "run dir not found in the last stdout line: '$OUT'" >&2
      RC=99
    fi
    [ "$RC" = 0 ] || OUT="-"
  fi
  tsv_add "$id" "$OUT" "$RC" "$start" "$(ts)"
}

# arm <id> <est_min>: protocol run of an arm (definition in arm_def); failures are logged, the job continues
arm() {
  local id="$1" est="$2" prev
  arm_def "$id"
  prev="$(resumed_dir "$id")"
  if [ -n "$prev" ]; then
    say "$id SKIP (reused from RESUME_TSV: $prev)"
    tsv_add "$id" "$prev" 0 resumed resumed
    return 0
  fi
  if ! fits "$est"; then
    say "$id SKIPPED time (needs ~$est min, $(left_min) min left)"
    tsv_add "$id" - skip_time "$(ts)" "$(ts)"
    RC=skip_time
    FAILS=$((FAILS + 1))
    [ "$DRY" = 1 ] || return 1
    echo "   (DRY_RUN: command shown anyway)"
  fi
  say "$id start (est $est min, $(left_min) min left)"
  exec_bench "$id" "$CFG" ${ARGS[@]+"${ARGS[@]}"}
  spend "$est"
  say "$id end rc=$RC $OUT"
  sync_results
  [ "$RC" = 0 ] || FAILS=$((FAILS + 1))
  return "$RC"
}

ref_warning() {   # ref_warning <arm>: a card-recipe arm failed or was skipped, so its reference was NOT written
  echo "!!!!!!!! WARNING: card-recipe reference NOT written ($1 rc=$RC or skipped); cosine_vs_ref below is vs an OLD reference !!!!!!!!"
  tsv_add "WARN-$1" - ref_not_written "$(ts)" "$(ts)"
  return 0
}

# gate <id> <est_min> <cmd...>: any failure ends the job (the EXIT trap still syncs)
gate() {
  local id="$1" est="$2" rc
  shift 2
  say "$id start (est $est min, $(left_min) min left)"
  run "$@"
  rc=$?
  spend "$est"
  if [ "$rc" != 0 ]; then say "$id FAILED rc=$rc: stopping the job"; exit 3; fi
  say "$id end rc=0"
}

# smoke <id>: 4-video plumbing run of an arm's config + args; quality off except for Ppix (a fast arm: quality on runs
# the query encode + query_embeddings.npz save before H1; plumbing-only, and only `pipeline: baseline` writes
# references, so no reference is touched). Any failure ends the job.
SMOKE=(--plumbing-only --set workload.limit=4 --set warmup=0 --set repeats=1 --set stage_repeats=0)
smoke() {
  arm_def "$1"
  local extra=(--set quality.enabled=false)
  [ "$1" = Ppix ] && extra=(--set quality.enabled=true)
  [ "$1" = Pmv ] && extra+=(--set "$PR.mv_cache=$MV_SMOKE")
  say "G1 smoke $1 start"
  exec_bench "G1-$1" "$CFG" ${ARGS[@]+"${ARGS[@]}"} "${SMOKE[@]}" ${extra[@]+"${extra[@]}"}
  spend 2
  if [ "$RC" != 0 ]; then say "G1 smoke $1 FAILED rc=$RC: stopping the job"; exit 3; fi
  say "G1 smoke $1 end rc=0 $OUT"
}

# ---------------------------------------------------------------- arms
BASE_FULL=configs/bench/baseline_full.yaml
EXACT_FULL=configs/bench/fast_gpupre_fused_packed_full.yaml
LOSSY_FULL=configs/bench/fast_gpupre_fused_packed_sage_fp8_full.yaml
BASE_DEV=configs/bench/baseline_dev.yaml
EXACT_DEV=configs/bench/fast_gpupre_fused_packed_dev.yaml
LOSSY_DEV=configs/bench/fast_gpupre_fused_packed_sage_fp8_dev.yaml
SAGE_DEV=configs/bench/fast_gpupre_fused_packed_sage_dev.yaml   # check (e) only: bf16 ViT, no FP8
MV_FULL="results/_cache/mv-$JOB"
MV_SMOKE="results/_cache/mv_smoke4-$JOB"
FA2=(--set pipeline_args.attn_implementation=flash_attention_2)
OV=(--set pipeline_args.fast.overlap.workers=4 --set pipeline_args.fast.overlap.torchcodec_threads=4
    --set pipeline_args.fast.overlap.depth=16)   # 4x4 decode grid, depth 16 (fp8_dev.sbatch)
N3=(--set warmup=1 --set repeats=3 --set stage_repeats=0)       # H: full tier
ONE=(--set warmup=0 --set repeats=1 --set stage_repeats=0)      # P: one pass
DEVP=(--set warmup=1 --set repeats=3 --set stage_repeats=1)     # D: protocol of record
SPEED=(--set warmup=1 --set repeats=2 --set stage_repeats=1)    # D: dev speed of pruned arms
AV=(--set workload.modality=audio_video_separate --set warmup=1 --set repeats=1 --set stage_repeats=0)
PR=pipeline_args.fast.prune
EST_PMV=22
EST_D=$((87 + 29 + 24 + 13 + 9 + 14 + 16 + 9))   # must match the `arm d...` estimates in main
EST_AV=$((55 + 20))
prune() {   # prune <signal> <placement> <match_fps> [length_alpha] [mv_cache]
  ARGS+=(--set "$PR.signal=$1" --set "$PR.placement=$2" --set "$PR.match_fps=$3" --set "$PR.length_alpha=${4:-0.0}"
         --set "$PR.seed=0")
  [ -n "${5:-}" ] && ARGS+=(--set "$PR.mv_cache=$5")
  return 0
}
arm_def() {   # sets CFG and ARGS for an arm id
  ARGS=()
  case "$1" in
    H1)    CFG=$BASE_FULL;  ARGS=("${FA2[@]}" "${N3[@]}") ;;
    H2)    CFG=$EXACT_FULL; ARGS=("${OV[@]}" "${N3[@]}") ;;
    H3)    CFG=$LOSSY_FULL; ARGS=("${OV[@]}" "${N3[@]}") ;;
    F1)    CFG=$LOSSY_FULL; ARGS=("${OV[@]}" "${ONE[@]}" --set video.fps=1) ;;
    F05)   CFG=$LOSSY_FULL; ARGS=("${OV[@]}" "${ONE[@]}" --set video.fps=0.5) ;;
    F025)  CFG=$LOSSY_FULL; ARGS=("${OV[@]}" "${ONE[@]}" --set video.fps=0.25) ;;
    Ppix)  CFG=$LOSSY_FULL; ARGS=("${OV[@]}" "${ONE[@]}"); prune pixel pre 1.0 ;;
    Pmv)   CFG=$LOSSY_FULL; ARGS=("${OV[@]}" "${ONE[@]}"); prune mv pre 1.0 0.0 "$MV_FULL" ;;
    Prand) CFG=$LOSSY_FULL; ARGS=("${OV[@]}" "${ONE[@]}"); prune random pre 1.0 ;;
    Ppost) CFG=$LOSSY_FULL; ARGS=("${OV[@]}" "${ONE[@]}"); prune pixel post 1.0 ;;
    Epost) CFG=$LOSSY_FULL; ARGS=("${OV[@]}" "${ONE[@]}"); prune embed post 1.0 ;;
    Plen)  CFG=$LOSSY_FULL; ARGS=("${OV[@]}" "${ONE[@]}"); prune pixel pre 1.0 0.5 ;;
    S1)    CFG=$LOSSY_FULL; ARGS=("${OV[@]}" "${ONE[@]}" --set video.fps=1); prune pixel pre 0.5 ;;
    S05)   CFG=$LOSSY_FULL; ARGS=("${OV[@]}" "${ONE[@]}" --set video.fps=0.5); prune pixel pre 0.25 ;;
    dH1)   CFG=$BASE_DEV;   ARGS=("${FA2[@]}" "${DEVP[@]}") ;;
    dH2)   CFG=$EXACT_DEV;  ARGS=("${OV[@]}" "${DEVP[@]}") ;;
    dH3)   CFG=$LOSSY_DEV;  ARGS=("${OV[@]}" "${DEVP[@]}") ;;
    dPpix) CFG=$LOSSY_DEV;  ARGS=("${OV[@]}" "${SPEED[@]}"); prune pixel pre 1.0 ;;
    dEpost) CFG=$LOSSY_DEV; ARGS=("${OV[@]}" "${SPEED[@]}"); prune embed post 1.0 ;;
    dS1)   CFG=$LOSSY_DEV;  ARGS=("${OV[@]}" "${SPEED[@]}" --set video.fps=1); prune pixel pre 0.5 ;;
    dF1)   CFG=$LOSSY_DEV;  ARGS=("${OV[@]}" "${SPEED[@]}" --set video.fps=1) ;;
    dF05)  CFG=$LOSSY_DEV;  ARGS=("${OV[@]}" "${SPEED[@]}" --set video.fps=0.5) ;;
    avH1)  CFG=$BASE_DEV;   ARGS=("${FA2[@]}" "${AV[@]}") ;;
    avH3)  CFG=$LOSSY_DEV;  ARGS=("${OV[@]}" "${AV[@]}") ;;
    *) echo "unknown arm $1" >&2; exit 2 ;;
  esac
}

stop_mv_cache() {   # the uv process and mv_probe's pool workers
  [ -n "$MV_PID" ] && kill "$MV_PID" 2>/dev/null
  pkill -f -- "--write-cache $MV_FULL" 2>/dev/null
  [ -n "$MV_PID" ] && wait "$MV_PID" 2>/dev/null
  MV_PID=""
  return 0
}
start_mv_cache() {
  if [ -n "$(resumed_dir Pmv)" ]; then say "MV cache not started (Pmv reused from RESUME_TSV)"; return 0; fi
  local cmd=("${PY[@]}" scripts/mv_probe.py --manifest data_manifests/full.jsonl --dataset-dir dataset/full
             --no-plain-decode --jobs 6 --threads 2 --write-cache "$MV_FULL" --out "$DIAG-mv_full.json")
  say "MV cache start (background, log $DIAG-mv_full.log)"
  if [ "$DRY" = 1 ]; then show "${cmd[@]}"; echo "  (background, > $DIAG-mv_full.log 2>&1)"; return 0; fi
  "${cmd[@]}" > "$DIAG-mv_full.log" 2>&1 &
  MV_PID=$!
}

# Pre-flight for Pmv: every manifest video has <id>.npz whose scores shape equals the input unit grid (T, Hu, Wu) that
# prune_budget.budget_tokens predicts at the config's video settings (fps 2). Also reports videos budget_tokens cannot
# read (None: the pipeline resolves them at forward time) and `capped` ones (match_fps grid has more tokens than the
# input grid). A video with an `error` in mv_probe's JSON (argv[4]) counts as missing.
# Exit 3 = cache not usable (missing npz, mv_probe error or a shape mismatch).
PREFLIGHT_PY='
import json, sys
from pathlib import Path
import numpy as np
import yaml
sys.path[:0] = [".", "src"]
from omni_embed_fastpath.fastpath.prune_budget import budget_tokens
cache, cfg_path, match_fps, probe_json = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]), Path(sys.argv[4])
cfg = yaml.safe_load(cfg_path.read_text())
w, v = cfg["workload"], cfg.get("video", {})
vopts = {"min_pixels": v.get("min_pixels", 6272), "max_pixels": v.get("max_pixels", 50176), "use_audio_in_video": False}
fps_in = float(v.get("fps") or 2.0)
rows = [json.loads(l) for l in Path(w["manifest"]).read_text().splitlines() if l.strip()]
errored = set()
if probe_json.is_file():
    errored = {str(x["id"]) for x in json.loads(probe_json.read_text())["videos"] if x.get("error")}
else:
    print(f"preflight: {probe_json} missing (mv_probe did not finish); checking the npz files only")
missing = [r["video_id"] for r in rows if r["video_id"] in errored or not (cache / (r["video_id"] + ".npz")).is_file()]
if missing:
    print(f"preflight: {len(missing)} of {len(rows)} npz missing or errored ({len(errored)} errored), e.g. {missing[:3]}"); sys.exit(3)
paths = [str(Path(w["dataset_dir"]) / r.get("file", r["video_id"] + ".mp4")) for r in rows]
budgets = budget_tokens(paths, fps_in, match_fps, vopts)
unreadable = [r["video_id"] for r, b in zip(rows, budgets) if b is None]
capped = [r["video_id"] for r, b in zip(rows, budgets) if b is not None and b["tokens_tgt"] > b["tokens_in"]]
bad = []
for r, b in zip(rows, budgets):
    if b is None:
        continue
    with np.load(cache / (r["video_id"] + ".npz")) as z:
        shape = tuple(int(x) for x in z["scores"].shape)
    if shape != tuple(b["grid_in"]):
        bad.append((r["video_id"], shape, tuple(b["grid_in"])))
print(f"preflight: {len(rows)} videos, fps {fps_in} -> match {match_fps}; unreadable {len(unreadable)} {unreadable[:5]}; "
      f"capped {len(capped)} {capped[:5]}; npz shape mismatches {len(bad)} {bad[:3]}")
if bad:
    sys.exit(3)
print("preflight ok")
'

mv_preflight_and_run() {   # wait for the background cache, check it, run Pmv or skip it with the reason
  local rc
  if [ -n "$(resumed_dir Pmv)" ]; then arm Pmv 22; return 0; fi
  local need=$EST_PMV
  want D && need=$((need + EST_D))
  want AV && need=$((need + EST_AV))   # B is inside RESERVE_MIN
  say "MV wait start (deadline: mv_probe is killed when fewer than $need min are left)"
  if [ -n "$MV_PID" ]; then
    while kill -0 "$MV_PID" 2>/dev/null; do
      if [ "$(left_min)" -lt "$need" ]; then
        stop_mv_cache
        say "MV wait TIMEOUT ($(left_min) min left < $need): mv_probe killed; Pmv SKIPPED"
        tsv_add Pmv - skip_mv_timeout "$(ts)" "$(ts)"
        FAILS=$((FAILS + 1))
        return 0
      fi
      sleep 30
    done
    wait "$MV_PID"; rc=$?; MV_PID=""
    say "MV wait end (mv_probe rc=$rc)"
  else
    say "MV wait end (no background process$([ "$DRY" = 1 ] && echo ', DRY_RUN'))"
  fi
  say "MV preflight start"
  run "${PY[@]}" -c "$PREFLIGHT_PY" "$MV_FULL" "$LOSSY_FULL" 1.0 "$DIAG-mv_full.json"
  rc=$?
  if [ "$rc" = 3 ]; then
    say "Pmv SKIPPED: MV cache not usable (see preflight line above)"
    tsv_add Pmv - skip_preflight "$(ts)" "$(ts)"
    FAILS=$((FAILS + 1))
    return 0
  elif [ "$rc" != 0 ]; then
    say "MV preflight errored rc=$rc (not a cache verdict): running Pmv anyway; mv_scores checks each video's shape"
  fi
  arm Pmv 22
}

# ---------------------------------------------------------------- bootstrap
MANIFEST_FULL=data_manifests/full.jsonl
BX=()   # extra paired_bootstrap flags for the next boot call
boot() {   # boot <name> <alpha> <base arm> <run arm>...: "run - base" for each run arm
  local name="$1" alpha="$2" base="$3" b a d runs=()
  shift 3
  b="$(rundir "$base")"
  if [ -z "$b" ]; then say "B $name SKIP (no run dir for base $base)"; return 0; fi
  for a in "$@"; do
    d="$(rundir "$a")"
    if [ -n "$d" ]; then runs+=(--run "$d"); else say "B $name: arm $a has no run dir, left out"; fi
  done
  if [ "${#runs[@]}" = 0 ]; then say "B $name SKIP (no run arms)"; return 0; fi
  say "B $name start (alpha $alpha, base $base)"
  if run "${PY[@]}" scripts/paired_bootstrap.py --base "$b" "${runs[@]}" --manifest "$MANIFEST_FULL" --n 50000 \
       --seed 0 --alpha "$alpha" ${BX[@]+"${BX[@]}"} --out "$DIAG-bootstrap_$name.json"; then
    say "B $name end rc=0"
  else
    say "B $name FAILED"; FAILS=$((FAILS + 1))
  fi
}
tokcheck() {   # tokcheck <run arm> <base arm>: --equal-tokens on its own (cheap n), non-fatal
  local r b
  r="$(rundir "$1")"; b="$(rundir "$2")"
  if [ -z "$r" ] || [ -z "$b" ]; then say "B tok_$1-$2 SKIP (missing run dir)"; return 0; fi
  if run "${PY[@]}" scripts/paired_bootstrap.py --base "$b" --run "$r" --manifest "$MANIFEST_FULL" --n 1000 --seed 0 \
       --equal-tokens --out "$DIAG-tokcheck_$1-$2.json"; then
    say "B tok_$1-$2 equal tokens: yes"
  else
    say "B tok_$1-$2 equal tokens: NO or error (see stderr above)"
  fi
}

# ---------------------------------------------------------------- main
echo "job $JOB on $(hostname) at $(date); $(git rev-parse --abbrev-ref HEAD 2>/dev/null) @ $(git rev-parse --short HEAD 2>/dev/null); STEPS=\"$STEPS\" LIMIT_MIN=$LIMIT_MIN MV_START=$MV_START DRY_RUN=$DRY${RESUME_TSV:+ RESUME_TSV=$RESUME_TSV}"
GPU_CMD=(nvidia-smi --query-gpu=timestamp,utilization.gpu,power.draw,clocks.sm,temperature.gpu --format=csv -lms 1000)
if [ "$DRY" = 1 ]; then
  show "${GPU_CMD[@]}"; echo "  (background for the whole job, > $DIAG-gpu_util.csv)"
else
  nvidia-smi --query-gpu=index,name,driver_version,memory.used --format=csv,noheader
  "${GPU_CMD[@]}" > "$DIAG-gpu_util.csv" 2>&1 &
  GPU_PID=$!
fi

if want G0; then
  gate G0-env 2 "${PY[@]}" scripts/check_env.py
  gate G0-data-dev 2 "${PY[@]}" scripts/download_dataset.py --tier dev --verify-only
  gate G0-data-full 4 "${PY[@]}" scripts/download_dataset.py --tier full --verify-only
  # --mv-cache: a path that never exists, so check (d) is skipped (it needs npz for check_prune's own 4 videos);
  # the MV path is exercised by the Pmv smoke in G1. Input fps / match fps as the arms: 2/1 (P*), 1/0.5 (S1),
  # 0.5/0.25 (S05).
  for fm in 2:1.0 1:0.5 0.5:0.25; do
    gate "G0-check_prune-f${fm%%:*}-m${fm#*:}" 4 "${PY[@]}" scripts/check_prune.py --config "$LOSSY_DEV" --limit 4 \
      --mv-cache "results/_cache/mv_none-$JOB" --video-fps "${fm%%:*}" --match-fps "${fm#*:}" --checks a,b,c,d
  done
  # (e) pruned-ViT geometry gate on the bf16 ViT (packed + Sage, no FP8): FP8 dynamic activation scales change with
  # the kept rows, so on the FP8 config (e) would measure quantization noise, not the mask geometry. Gated per block
  # (attention fed the full run's inputs), not end to end: bf16 GEMM row-count noise is amplified by the ViT (74964).
  gate G0-check_prune-e-bf16 4 "${PY[@]}" scripts/check_prune.py --config "$SAGE_DEV" --limit 4 --checks e \
    --vit-min-cos 0.9999
fi

if want G1; then
  gate G1-mv_smoke4 3 "${PY[@]}" scripts/mv_probe.py --manifest "$MANIFEST_FULL" --dataset-dir dataset/full --limit 4 \
    --jobs 4 --no-plain-decode --write-cache "$MV_SMOKE" --out "$DIAG-mv_smoke4.json"
  # dH1-dH3 are not smoked: same code paths as H1-H3 (only the manifest differs)
  for a in H1 H2 H3 F1 F05 F025 Ppix Prand Ppost Epost Plen S1 S05 Pmv avH1 avH3; do smoke "$a"; done
  sync_results
fi

[ "$MV_START" = after_g1 ] && want P && start_mv_cache

if want H; then
  arm H1 410 || ref_warning H1   # card recipe; FIRST full-tier arm: writes the full reference later arms use
  arm H2 125
  arm H3 105   # = F2
fi

[ "$MV_START" != after_g1 ] && want P && start_mv_cache

if want P; then
  # primary-pair arms first (a timeout then loses descriptive arms only); Pmv last, after its pre-flight
  arm F1 20; arm Ppix 22; arm Prand 22; arm Ppost 25; arm F05 15; arm S1 14
  arm F025 12; arm S05 10; arm Epost 25; arm Plen 22
  mv_preflight_and_run
fi

if want D; then
  arm dH1 87 || ref_warning dH1   # dev card recipe; FIRST dev arm: writes the dev reference
  arm dH2 29
  arm dH3 24
  # dev speed, protocol-matched for the primary pairs (Ppix vs F1, S1 vs F05)
  arm dF1 13; arm dF05 9; arm dPpix 14; arm dEpost 16; arm dS1 9
fi

if want AV; then
  arm avH1 55 || ref_warning avH1   # writes the dev audio_video_separate reference
  arm avH3 20
fi

if want B; then
  say "B start"
  for a in Ppix Pmv Prand Ppost Epost; do tokcheck "$a" F1; done
  tokcheck S1 F05
  tokcheck S05 F025
  # primary, Bonferroni over 4 pairs (98.75 % CIs); name = run - base
  boot primary_Ppix-F1 0.0125 F1 Ppix
  boot primary_Ppix-Prand 0.0125 Prand Ppix
  boot primary_Ppost-Ppix 0.0125 Ppix Ppost
  boot primary_S1-F05 0.0125 F05 S1
  # descriptive (95 %)
  boot desc_Pmv-F1 0.05 F1 Pmv
  boot desc_Pmv-Prand 0.05 Prand Pmv
  boot desc_Epost-Ppost 0.05 Ppost Epost
  boot desc_Epost-F1 0.05 F1 Epost
  boot desc_Plen-Ppix 0.05 Ppix Plen
  boot desc_S05-F025 0.05 F025 S05
  for a in F1 F05 F025 Ppix Pmv Prand Ppost Epost Plen S1 S05; do boot "desc_$a-F2" 0.05 F2 "$a"; done   # F1-F2 = CI width
  # item 4: exact / lossy vs card recipe; baseline and fast encode queries differently -> each arm its own queries
  BX=(--own-queries)
  boot desc_H2-H1_ownq 0.05 H1 H2
  boot desc_H3-H1_ownq 0.05 H1 H3
  BX=()
  say "B end"
fi

sync_results
echo "runs:"; column -t -s "$(printf '\t')" "$TSV" 2>/dev/null || cat "$TSV"
echo "all done $(date); failed or skipped steps: $FAILS; elapsed $(elapsed_min) min"
[ "$FAILS" = 0 ] || exit 1
exit 0
