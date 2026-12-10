"""FineVideo subset tooling.

Modes (tier = dev|full):
  --build-manifest   metadata-only selection (reads ONLY the `json` column of sampled parquet shards via
                     HfFileSystem; never downloads video bytes). Run once by the manifest creator.
  (default)          read the COMMITTED manifest only (never re-samples); download exactly those rows pinned
                     to the recorded dataset revision; verify size/sha256; resumable + idempotent + retries.
  --finalize         after a download: ffprobe every file, fill size_bytes/sha256/has_audio/width/height into
                     the manifest and rewrite <tier>.meta.json (manifest hash). Run once by the manifest creator.
  --verify-only      re-check files against the manifest (size + sha256), no download.
  --push             upload the (finalized, verified) tier + dataset card to the mirror named by $DATASET_MIRROR.
  --source           finevideo (default: stream from upstream) | mirror (pull from $DATASET_MIRROR, a Hugging Face
                     dataset repo made with --push).

Fails loudly (non-zero exit) if a manifest video is unavailable upstream; never substitutes another video.
A removed video requires a NEW manifest version.

Data is CC-BY (YouTube Creative Commons). Attribution info is kept in the manifest and in
dataset/<tier>/ATTRIBUTION.jsonl.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "HuggingFaceFV/finevideo"
MIRROR_REPO = os.environ.get("DATASET_MIRROR", "")  # optional Hugging Face dataset mirror, e.g. "<user>/<name>"
TIERS = {
    # n: target videos; target/hard: size budget in bytes; scan: parquet shards to sample metadata from
    "dev": {"seed": 20261023, "n": 150, "target": 2.5e9, "hard": 4.0e9, "scan": 60, "dl_shards": 6},
    "full": {"seed": 20261024, "n": 1000, "target": 15e9, "hard": 20e9, "scan": 200, "dl_shards": 32},
}
# duration buckets (seconds) and their share of the selection; keeps the long tail (>=600 s)
BUCKETS = [(0, 60, 0.15), (60, 180, 0.25), (180, 300, 0.20), (300, 600, 0.25), (600, math.inf, 0.15)]
log = logging.getLogger("download_dataset")


def paths(tier: str) -> dict[str, Path]:
    return {
        "manifest": ROOT / "data_manifests" / f"{tier}.jsonl",
        "meta": ROOT / "data_manifests" / f"{tier}.meta.json",
        "dir": ROOT / "dataset" / tier,
        "cache": ROOT / "dataset" / "_meta_cache",
    }


# ----------------------------------------------------------------------------- helpers
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_sha() -> str | None:
    """Last commit touching this script; if uncommitted, `uncommitted-blob:<git blob sha>` of the file."""
    r = subprocess.run(["git", "log", "-1", "--format=%H", "--", "scripts/download_dataset.py"], cwd=ROOT, capture_output=True, text=True, check=False)
    if r.stdout.strip():
        return r.stdout.strip()
    b = subprocess.run(["git", "hash-object", "scripts/download_dataset.py"], cwd=ROOT, capture_output=True, text=True, check=False)
    return f"uncommitted-blob:{b.stdout.strip()}" if b.stdout.strip() else None


def retry(fn, what: str, attempts: int = 5):
    for i in range(attempts):
        try:
            return fn()
        except Exception as e:
            if i == attempts - 1:
                raise
            wait = min(60, 2**i * 2)
            log.warning("%s failed (%s: %s); retry %d/%d in %ds", what, type(e).__name__, e, i + 1, attempts - 1, wait)
            time.sleep(wait)


def video_id_from(meta: dict) -> str:
    name = meta.get("original_json_filename")
    if not name:
        raise KeyError("json has no original_json_filename")
    return Path(str(name)).stem


def load_manifest(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_manifest(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows)
    path.write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


# ----------------------------------------------------------------------------- build manifest
def _fs_and_revision():
    from huggingface_hub import HfApi, HfFileSystem

    api = HfApi()
    info = api.dataset_info(REPO)
    sha = info.sha
    shards = sorted(s.rfilename for s in info.siblings if s.rfilename.startswith("data/") and s.rfilename.endswith(".parquet"))
    return HfFileSystem(), sha, shards


def _shard_url(sha: str, shard: str) -> str:
    return f"datasets/{REPO}@{sha}/{shard}"


def scan_shard(fs, sha: str, shard: str) -> list[dict]:
    """Read ONLY the json column; shard mp4 size comes from parquet column-chunk metadata."""
    import pyarrow.parquet as pq

    with fs.open(_shard_url(sha, shard), "rb") as f:
        pf = pq.ParquetFile(f)
        names = pf.schema_arrow.names
        if "json" not in names or "mp4" not in names:
            raise RuntimeError(f"{shard}: unexpected columns {names}")
        mp4_idx = names.index("mp4")
        out = []
        for rg in range(pf.num_row_groups):
            md = pf.metadata.row_group(rg)
            tbl = pf.read_row_group(rg, columns=["json"])
            shard_bytes = md.column(mp4_idx).total_uncompressed_size
            for r, v in enumerate(tbl.column("json").to_pylist()):
                meta = json.loads(v) if isinstance(v, (str, bytes)) else v
                out.append({"shard": shard, "row_group": rg, "row_in_group": r, "shard_bytes": shard_bytes, "meta": meta})
        return out


def collect_metadata(tier: str, args) -> tuple[str, list[dict]]:
    cfg, p = TIERS[tier], paths(tier)
    fs, sha, shards = _fs_and_revision()
    if args.revision:
        sha = args.revision
    rng = random.Random(cfg["seed"])
    n_scan = args.scan_shards or cfg["scan"]
    chosen = sorted(rng.sample(shards, min(n_scan, len(shards))))
    log.info("dataset revision %s: %d shards total, scanning %d (json column only)", sha, len(shards), len(chosen))
    p["cache"].mkdir(parents=True, exist_ok=True)
    cache = p["cache"] / f"scan_{tier}_{sha[:10]}.jsonl"
    done: dict[str, list[dict]] = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            d = json.loads(line)
            done.setdefault(d["shard"], []).append(d)
    with open(cache, "a") as cf:
        for i, shard in enumerate(chosen, 1):
            if shard in done:
                continue
            rows = retry(lambda s=shard: scan_shard(fs, sha, s), f"scan {shard}")
            for d in rows:
                cf.write(json.dumps(d) + "\n")
            cf.flush()
            done[shard] = rows
            log.info("scanned %d/%d %s (%d rows)", i, len(chosen), shard, len(rows))
    rows = [d for s in chosen for d in done[s]]
    return sha, rows


def duration_of(meta: dict) -> float:
    return float(meta.get("duration_seconds") or 0)


def bucket_index(d: float) -> int:
    for i, (lo, hi, _) in enumerate(BUCKETS):
        if lo <= d < hi:
            return i
    return len(BUCKETS) - 1


def stats_markdown(rows: list[dict]) -> str:
    import numpy as np

    d = np.array([duration_of(r["meta"]) for r in rows])
    cats: dict[str, int] = {}
    for r in rows:
        c = r["meta"].get("content_parent_category", "?")
        cats[c] = cats.get(c, 0) + 1
    pct = {p: float(np.percentile(d, p)) for p in (0, 5, 25, 50, 75, 90, 95, 99, 100)}
    lines = [f"Scanned rows: {len(rows)}; mean duration {d.mean():.1f}s", "", "| percentile | duration (s) |", "|---|---|"]
    lines += [f"| p{p} | {v:.0f} |" for p, v in pct.items()]
    lines += ["", "| duration bucket (s) | videos | share |", "|---|---|---|"]
    for i, (lo, hi, _) in enumerate(BUCKETS):
        c = int(sum(bucket_index(x) == i for x in d))
        lines.append(f"| [{lo}, {hi if hi != math.inf else 'inf'}) | {c} | {c / len(d):.1%} |")
    lines += ["", "| parent category | videos |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in sorted(cats.items(), key=lambda kv: -kv[1])]
    return "\n".join(lines)


def add_size_estimates(rows: list[dict]) -> None:
    """est_bytes per video = shard mp4 bytes * (video duration / total duration of the shard's videos)."""
    dur: dict[str, float] = {}
    for r in rows:
        dur[r["shard"]] = dur.get(r["shard"], 0.0) + max(duration_of(r["meta"]), 1.0)
    for r in rows:
        r["est_bytes"] = r["shard_bytes"] * max(duration_of(r["meta"]), 1.0) / dur[r["shard"]]


def choose_shards(rows: list[dict], tier: str) -> list[str]:
    """A video can only be fetched by reading its whole shard (~0.5 GB, the mp4 column is one dictionary
    page), so the sample is concentrated in `dl_shards` shards chosen by seed. Re-draw (deterministically)
    until the pool has a long tail (>= 10 videos >= 600 s) and >= 8 parent categories.
    """
    cfg = TIERS[tier]
    rng = random.Random(cfg["seed"] + 1)
    shards = sorted({r["shard"] for r in rows})
    for _ in range(500):
        pick = rng.sample(shards, min(cfg["dl_shards"], len(shards)))
        pool = [r for r in rows if r["shard"] in pick]
        tail = sum(duration_of(r["meta"]) >= 600 for r in pool)
        ncat = len({r["meta"].get("content_parent_category") for r in pool})
        if tail >= 10 and ncat >= 8:
            return sorted(pick)
    raise SystemExit("could not find a shard set with long tail + category coverage; raise --scan-shards")


def select(rows: list[dict], tier: str) -> list[dict]:
    cfg = TIERS[tier]
    rng = random.Random(cfg["seed"] + 2)
    add_size_estimates(rows)
    picked_shards = choose_shards(rows, tier)
    log.info("download shards (%d, ~%.1f GB network traffic): %s", len(picked_shards), sum(
        {r["shard"]: r["shard_bytes"] for r in rows}[s] for s in picked_shards) / 1e9, picked_shards)
    rows = [r for r in rows if r["shard"] in set(picked_shards)]
    byb: list[dict[str, list[dict]]] = [{} for _ in BUCKETS]
    for r in rows:
        m = r["meta"]
        if not m.get("original_json_filename"):
            continue
        byb[bucket_index(duration_of(m))].setdefault(m.get("content_parent_category", "?"), []).append(r)
    scale = 1.0
    for _ in range(12):
        chosen: list[dict] = []
        for (_, _, share), cats in zip(BUCKETS, byb):
            quota = max(1, round(cfg["n"] * share * scale))
            pools = {c: rng_shuffled(v, rng) for c, v in sorted(cats.items())}
            order = sorted(pools)
            rng.shuffle(order)
            picked = 0
            while picked < quota and any(pools.values()):  # round-robin over categories
                for c in order:
                    if pools[c] and picked < quota:
                        chosen.append(pools[c].pop())
                        picked += 1
        total = sum(r["est_bytes"] or 0 for r in chosen)
        if total <= cfg["target"]:
            break
        scale *= max(0.5, cfg["target"] / total) * 0.97
    total = sum(r["est_bytes"] or 0 for r in chosen)
    log.info("selected %d videos, estimated %.2f GB (target %.1f GB, hard %.1f GB)", len(chosen), total / 1e9, cfg["target"] / 1e9, cfg["hard"] / 1e9)
    if total > cfg["hard"]:
        raise SystemExit(f"ABORT: estimated size {total / 1e9:.2f} GB exceeds hard limit {cfg['hard'] / 1e9:.1f} GB")
    return chosen


def rng_shuffled(v: list, rng: random.Random) -> list:
    v = list(v)
    rng.shuffle(v)
    return v


def queries_of(meta: dict) -> list[str]:
    qa = (meta.get("content_metadata") or {}).get("qAndA") or []
    return [q["question"] for q in qa if isinstance(q, dict) and q.get("question")]


def build_manifest(tier: str, args) -> int:
    p = paths(tier)
    sha, rows = collect_metadata(tier, args)
    md = stats_markdown(rows)
    (p["cache"] / f"stats_{tier}.md").write_text(md)
    print(md)
    chosen = select(rows, tier)
    out = []
    for r in sorted(chosen, key=lambda r: video_id_from(r["meta"])):
        m = r["meta"]
        vid = video_id_from(m)
        out.append({
            "video_id": vid, "file": f"{vid}.mp4",
            "category": m.get("content_parent_category"), "fine_category": m.get("content_fine_category"),
            "duration_s": duration_of(m), "resolution": m.get("resolution"),
            "shard": r["shard"], "row_group": r["row_group"], "row_in_group": r["row_in_group"],
            "est_bytes": r["est_bytes"],
            "queries": queries_of(m),
            "youtube_title": m.get("youtube_title"), "youtube_channel": m.get("youtube_channel"),
            "youtube_upload_date": m.get("youtube_upload_date"), "license": "CC-BY",
            "size_bytes": None, "sha256": None, "has_audio": None,
        })
    h = write_manifest(p["manifest"], out)
    meta = {"dataset": REPO, "dataset_revision": sha, "seed": TIERS[tier]["seed"], "scan_shards": args.scan_shards or TIERS[tier]["scan"],
            "n_videos": len(out), "selection_script_git_sha": git_sha(), "manifest_sha256": h, "finalized": False,
            "buckets": [[lo, None if hi == math.inf else hi, share] for lo, hi, share in BUCKETS]}
    p["meta"].write_text(json.dumps(meta, indent=2))
    log.info("wrote %s and %s", p["manifest"], p["meta"])
    return 0


# ----------------------------------------------------------------------------- download
def verify_file(f: Path, row: dict, full: bool) -> bool:
    if not f.exists() or f.stat().st_size == 0:
        return False
    if row.get("size_bytes") is not None and f.stat().st_size != row["size_bytes"]:
        return False
    if full and row.get("sha256"):
        return sha256_file(f) == row["sha256"]
    return True


def download_finevideo(tier: str, args) -> int:
    from concurrent.futures import ThreadPoolExecutor, as_completed

    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    p = paths(tier)
    if not p["manifest"].exists():
        raise SystemExit(f"{p['manifest']} not found. (Manifest creator: run with --build-manifest first.)")
    rows, meta = load_manifest(p["manifest"]), json.loads(p["meta"].read_text())
    sha = meta["dataset_revision"]
    p["dir"].mkdir(parents=True, exist_ok=True)
    todo = [r for r in rows if not verify_file(p["dir"] / r["file"], r, full=True)]
    log.info("%d/%d files already verified; %d to download (revision %s)", len(rows) - len(todo), len(rows), len(todo), sha[:10])
    byshard: dict[str, list[dict]] = {}
    for r in todo:
        byshard.setdefault(r["shard"], []).append(r)

    def process_shard(shard: str, rs: list[dict]) -> tuple[int, list[str]]:
        failures: list[str] = []
        written = 0
        try:
            fs = HfFileSystem()

            def fetch():
                got = []
                with fs.open(_shard_url(sha, shard), "rb") as f:
                    pf = pq.ParquetFile(f)
                    for rg in sorted({r["row_group"] for r in rs}):
                        tbl = pf.read_row_group(rg, columns=["json", "mp4"])
                        for r in rs:
                            if r["row_group"] != rg:
                                continue
                            j = tbl.column("json")[r["row_in_group"]].as_py()
                            j = json.loads(j) if isinstance(j, (str, bytes)) else j
                            got.append((r, j, tbl.column("mp4")[r["row_in_group"]].as_py()))
                return got

            for r, j, mp4 in retry(fetch, f"download {shard}"):
                if video_id_from(j) != r["video_id"]:
                    failures.append(f"{r['video_id']}: row at {shard}[{r['row_group']}/{r['row_in_group']}] is now {video_id_from(j)} (upstream changed)")
                    continue
                tmp = p["dir"] / (r["file"] + ".part")
                tmp.write_bytes(mp4)
                if r.get("size_bytes") is not None and tmp.stat().st_size != r["size_bytes"]:
                    failures.append(f"{r['video_id']}: size {tmp.stat().st_size} != manifest {r['size_bytes']}")
                    tmp.unlink()
                    continue
                if r.get("sha256") and sha256_file(tmp) != r["sha256"]:
                    failures.append(f"{r['video_id']}: sha256 mismatch")
                    tmp.unlink()
                    continue
                os.replace(tmp, p["dir"] / r["file"])
                written += 1
        except FileNotFoundError as e:
            failures += [f"{r['video_id']}: shard {shard} not found upstream ({e})" for r in rs]
        except Exception as e:  # noqa: BLE001
            failures += [f"{r['video_id']}: {type(e).__name__}: {e}" for r in rs]
        return written, failures

    done = 0
    shards_done = 0
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(process_shard, s, rs): s for s, rs in sorted(byshard.items())}
        for fut in as_completed(futs):
            n, fails = fut.result()
            done += n
            shards_done += 1
            failures += fails
            log.info("downloaded shard %s: %d files (%d/%d done)", futs[fut], n, shards_done, len(byshard))
    write_attribution(p["dir"], rows)
    if failures:
        print("\nFAILED (no substitution performed; create a new manifest version):", file=sys.stderr)
        print("\n".join("  " + x for x in failures), file=sys.stderr)
        return 2
    log.info("%s dataset complete: %d files", tier, len(rows))
    return 0


def write_attribution(d: Path, rows: list[dict]) -> None:
    with open(d / "ATTRIBUTION.jsonl", "w") as f:
        f.writelines(json.dumps({k: r.get(k) for k in ("video_id", "youtube_title", "youtube_channel", "youtube_upload_date", "license")}) + "\n" for r in rows)
    (d / "LICENSE.txt").write_text(
        "FineVideo (HuggingFaceFV/finevideo): videos originally shared on YouTube under Creative Commons "
        "Attribution (CC-BY). Attribution per video in ATTRIBUTION.jsonl. Dataset use is subject to the FineVideo terms of use.\n")


def verify_only(tier: str) -> int:
    p = paths(tier)
    rows = load_manifest(p["manifest"])
    bad = [r["video_id"] for r in rows if not verify_file(p["dir"] / r["file"], r, full=True)]
    print(f"{len(rows) - len(bad)}/{len(rows)} verified" + (f"; BAD/MISSING: {bad[:10]}{'...' if len(bad) > 10 else ''}" if bad else ""))
    return 1 if bad else 0


def pull_mirror(tier: str) -> int:
    from huggingface_hub import snapshot_download

    p = paths(tier)
    if not p["manifest"].exists():
        raise SystemExit(f"{p['manifest']} not found. (Manifest creator: run with --build-manifest first.)")
    snapshot_download(MIRROR_REPO, repo_type="dataset", allow_patterns=[f"{tier}/*"], local_dir=ROOT / "dataset", max_workers=8)
    return verify_only(tier)


def write_card() -> None:
    tiers = []
    for t in TIERS:
        mp = paths(t)["meta"]
        if mp.exists():
            m = json.loads(mp.read_text())
            if m.get("finalized"):
                tiers.append((t, m))
    configs = "".join(f"- config_name: {t}\n  data_files: \"{t}/**\"\n" for t, _ in tiers)
    table = "".join(
        f"| {t} | {m['n_videos']} | {m['total_bytes'] / 1e9:.2f} | {m['seed']} | `{m['manifest_sha256']}` |\n" for t, m in tiers)
    rev = tiers[0][1]["dataset_revision"] if tiers else "?"
    pull = "".join(f"uv run python scripts/download_dataset.py --tier {t}\n" for t, _ in tiers)
    card = f"""---
license: cc-by-4.0
pretty_name: FineVideo subsets (omni-embed-nemotron retrieval benchmarks)
tags:
- video
- audio
- retrieval
- finevideo
source_datasets:
- HuggingFaceFV/finevideo
size_categories:
- n<1K
configs:
{configs}---

# FineVideo subsets

Duration-bucketed subsets of [HuggingFaceFV/finevideo](https://huggingface.co/datasets/HuggingFaceFV/finevideo)
(pinned at revision `{rev}`), used for tri-modal retrieval benchmarks with omni-embed-nemotron-3b.

| tier | videos | total GB | seed | manifest sha256 |
|---|---|---|---|---|
{table}
## Layout

- `<tier>/<video_id>.mp4`
- `<tier>/metadata.jsonl` (videofolder convention; `file_name` plus all manifest fields)
- `<tier>/ATTRIBUTION.jsonl`
- `<tier>/LICENSE.txt`

## Pull

In the project repo:

```
{pull}```

or:

```
hf download {MIRROR_REPO} --repo-type dataset --include "<tier>/*" --local-dir dataset
```

## License and attribution

FineVideo (HuggingFaceFV/finevideo): videos originally shared on YouTube under Creative Commons
Attribution (CC-BY). Attribution per video in ATTRIBUTION.jsonl. Dataset use is subject to the FineVideo
terms of use.

Selection procedure: `scripts/download_dataset.py --build-manifest` in the project repo.
"""
    (ROOT / "dataset" / "README.md").write_text(card)


def push_mirror(tier: str) -> int:
    from huggingface_hub import HfApi

    p = paths(tier)
    meta = json.loads(p["meta"].read_text())
    if not meta.get("finalized"):
        print(f"refusing to push {tier}: manifest not finalized (run --finalize)", file=sys.stderr)
        return 2
    if verify_only(tier) != 0:
        print(f"refusing to push {tier}: local files do not match manifest", file=sys.stderr)
        return 2
    rows = load_manifest(p["manifest"])
    with open(p["dir"] / "metadata.jsonl", "w") as f:
        f.writelines(json.dumps({"file_name": r["file"], **{k: v for k, v in r.items() if k != "file"}}) + "\n" for r in rows)
    write_attribution(p["dir"], rows)
    write_card()
    api = HfApi()
    api.create_repo(MIRROR_REPO, repo_type="dataset", exist_ok=True)
    api.upload_folder(
        repo_id=MIRROR_REPO, repo_type="dataset", folder_path=ROOT / "dataset",
        allow_patterns=[f"{tier}/*", "README.md"],
        commit_message=f"Upload {tier} tier: {len(rows)} videos, manifest {meta['manifest_sha256'][:12]}")
    return 0


def ffprobe(f: Path) -> dict:
    r = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(f)], capture_output=True, text=True, check=False)
    if r.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {f}: {r.stderr.strip()}")
    return json.loads(r.stdout)


def finalize(tier: str) -> int:
    p = paths(tier)
    rows = load_manifest(p["manifest"])
    no_audio, bad = [], []
    for r in rows:
        f = p["dir"] / r["file"]
        if not f.exists():
            bad.append(r["video_id"])
            continue
        try:
            info = ffprobe(f)
        except RuntimeError as e:
            bad.append(f"{r['video_id']}: {e}")
            continue
        streams = info["streams"]
        v = next((s for s in streams if s["codec_type"] == "video"), None)
        r["has_audio"] = any(s["codec_type"] == "audio" for s in streams)
        r["width"], r["height"] = (v["width"], v["height"]) if v else (None, None)
        r["probe_duration_s"] = float(info["format"].get("duration", 0)) or None
        r["size_bytes"] = f.stat().st_size
        r["sha256"] = sha256_file(f)
        if not r["has_audio"]:
            no_audio.append(r["video_id"])
    if bad:
        print("cannot finalize; missing/undecodable:", bad, file=sys.stderr)
        return 2
    h = write_manifest(p["manifest"], rows)
    meta = json.loads(p["meta"].read_text())
    meta.update({"manifest_sha256": h, "finalized": True, "total_bytes": sum(r["size_bytes"] for r in rows), "videos_without_audio": no_audio})
    if not meta.get("selection_script_git_sha"):
        meta["selection_script_git_sha"] = git_sha()
    p["meta"].write_text(json.dumps(meta, indent=2))
    print(f"finalized {len(rows)} videos, {meta['total_bytes'] / 1e9:.2f} GB, {len(no_audio)} without audio: {no_audio}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier", choices=list(TIERS), required=True)
    ap.add_argument("--build-manifest", action="store_true")
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--scan-shards", type=int, default=None, help="override number of parquet shards scanned for metadata")
    ap.add_argument("--revision", default=None, help="(build-manifest) pin a specific dataset revision SHA")
    ap.add_argument("--source", choices=["mirror", "finevideo"], default="finevideo", help="download source")
    ap.add_argument("--push", action="store_true", help=f"upload the tier to {MIRROR_REPO}")
    ap.add_argument("--workers", type=int, default=4, help="finevideo download shard concurrency")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for noisy in ("httpx", "httpcore", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if args.build_manifest:
        return build_manifest(args.tier, args)
    if args.finalize:
        return finalize(args.tier)
    if args.verify_only:
        return verify_only(args.tier)
    if (args.push or args.source == "mirror") and not MIRROR_REPO:
        raise SystemExit("set DATASET_MIRROR=<hf-user>/<dataset> to use --push or --source mirror")
    if args.push:
        return push_mirror(args.tier)
    if args.source == "mirror":
        return pull_mirror(args.tier)
    return download_finevideo(args.tier, args)


if __name__ == "__main__":
    raise SystemExit(main())
