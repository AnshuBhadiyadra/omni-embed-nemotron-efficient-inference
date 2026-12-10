"""How many frame pairs are exact (or near) duplicates? Upper bound for exact ViT memoization.

The Qwen2.5-Omni vision encoder attends within a frame pair (temporal_patch_size 2) only, so identical decoded frame
pairs give identical ViT outputs. For each video: decode at the benchmark's sampling (fps 2, torchcodec, uint8),
hash every pair (frames 2i, 2i+1) and count pairs whose hash was already seen in the same video (exact) and pairs
whose max abs pixel diff to the previous pair is <= 2 uint8 levels (near, lossy: NOT exact).

  uv run python scripts/dup_pairs_stats.py --workers 4 [--limit N]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]


def one(args: tuple[str, str]) -> dict:
    import os

    os.environ["TORCHCODEC_NUM_THREADS"] = "2"
    import torch

    torch.set_num_threads(1)
    from omni_embed_fastpath.fastpath import gpu_pre

    vid, path = args
    frames = gpu_pre.read_frames({"video_path": path, "fps": 2})
    n = frames.shape[0] // 2
    pairs = frames[: 2 * n].view(n, 2, *frames.shape[1:])
    seen: set[bytes] = set()
    exact = 0
    near = 0
    prev = None
    for i in range(n):
        h = hashlib.blake2b(pairs[i].numpy().tobytes(), digest_size=16).digest()
        if h in seen:
            exact += 1
        seen.add(h)
        if prev is not None and int((pairs[i].int() - prev.int()).abs().max()) <= 2:
            near += 1
        prev = pairs[i]
    return {"video_id": vid, "pairs": n, "exact_dup": exact, "near_dup_vs_prev": near}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data_manifests/dev.jsonl")
    ap.add_argument("--dataset-dir", default="dataset/dev")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    rows = [json.loads(line) for line in (ROOT / a.manifest).read_text().splitlines() if line.strip()]
    rows = rows[: a.limit]
    jobs = [(r["video_id"] if "video_id" in r else r["file"][:-4], str(ROOT / a.dataset_dir / r["file"])) for r in rows]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(one, jobs))
    tp = sum(r["pairs"] for r in res)
    te = sum(r["exact_dup"] for r in res)
    tn = sum(r["near_dup_vs_prev"] for r in res)
    print(f"videos={len(res)} pairs={tp} exact_dup={te} ({te / tp:.2%}) near_dup(<=2 levels vs prev)={tn} ({tn / tp:.2%})")
    top = sorted(res, key=lambda r: -r["exact_dup"] / max(r["pairs"], 1))[:8]
    for r in top:
        print(f"  {r['video_id']}: exact {r['exact_dup']}/{r['pairs']} near {r['near_dup_vs_prev']}")
    (ROOT / "results" / "dup_pairs_dev.json").write_text(json.dumps(res))


if __name__ == "__main__":
    main()
