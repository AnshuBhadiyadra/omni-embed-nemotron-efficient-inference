"""Re-score retrieval for a finished run with padding-free (one query per forward) query embeddings.

Documents come from the baseline reference cache (`results/_cache/ref_embeddings/<key>.npz`, the baseline's video
embeddings; fast variants match them at cosine >= 0.999), queries are re-encoded with batch size 1 using the
baseline pipeline. Use for results produced before the harness encoded queries one at a time.

  uv run python scripts/rescore_retrieval.py --config configs/bench/baseline_dev.yaml [--attn sdpa|flash_attention_2]
Prints JSON retrieval metrics (also written to results/_rescored/<key>.json).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/bench/baseline_dev.yaml")
    ap.add_argument("--attn", default=None, help="attn_implementation override (default: config's)")
    a = ap.parse_args()

    from benchmark.harness.quality import load_ref, ref_cache_key, ref_cache_path, retrieval_metrics
    from benchmark.workloads import build_workload
    from omni_embed_fastpath.instrument import StageRecorder
    from omni_embed_fastpath.pipelines.base import get_pipeline

    cfg = yaml.safe_load((ROOT / a.config).read_text())
    wl = build_workload(cfg["workload"])
    proc = {"video": cfg.get("video", {}), "audio": cfg.get("audio", {}), "args": (cfg.get("pipeline_args") or {}).get("processor", {})}
    key = ref_cache_key(wl.manifest_hash, proc, wl.modality.value)
    ref = load_ref(ref_cache_path(ROOT / "results", key))
    if ref is None:
        sys.exit(f"no reference embeddings for key {key}")
    ids, docs = ref
    assert ids == [r["video_id"] for r in wl.rows], "reference ids differ from manifest order"

    pcfg = {"gpus": cfg.get("gpus", {"ids": [0]}), "video": cfg.get("video", {}), "audio": cfg.get("audio", {})}
    if a.attn:
        pcfg["attn_implementation"] = a.attn
    pipe = get_pipeline("baseline")(pcfg, StageRecorder(sync_timing=False))
    pipe.load()
    qs, rel = wl.queries()
    q = np.concatenate([pipe.encode_texts(qs[i : i + 1]).embeddings.detach().float().cpu().numpy() for i in range(len(qs))])
    ks = tuple(cfg.get("quality", {}).get("ks", (1, 5, 10)))
    res = retrieval_metrics(q, docs, rel, ks)
    out = ROOT / "results" / "_rescored"
    out.mkdir(exist_ok=True)
    (out / f"{key}.json").write_text(json.dumps({"attn": a.attn, "config": a.config, **res}, indent=2))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
