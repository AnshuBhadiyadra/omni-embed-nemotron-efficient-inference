"""Does padding change a text embedding? (sdpa + bidirectional override risk.)

In transformers 5.x the Qwen2.5-Omni text model builds its mask with `create_causal_mask`. The NVIDIA
remote code sets `self_attn.is_causal = False`, which sdpa only honours when no mask tensor is
materialised, i.e. batch size 1 or no padding. With padding (the harness encodes queries in batches
of 32) the materialised mask may be causal + padding, which would silently make padded queries causal.

This script embeds the first N dev queries one at a time and in one padded batch and prints the
row-wise cosine. Exact (>= 0.999) means padding is harmless; < 0.99 confirms the bug.

    uv run python scripts/check_padded_queries.py [--attn sdpa|flash_attention_2] [--n 32]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--manifest", default=str(ROOT / "data_manifests" / "dev.jsonl"))
    args = ap.parse_args()

    import torch

    from omni_embed_fastpath.instrument import StageRecorder
    from omni_embed_fastpath.pipelines.baseline import BaselinePipeline

    queries: list[str] = []
    for line in Path(args.manifest).read_text().splitlines():
        if line.strip():
            queries.extend(json.loads(line).get("queries", []))
        if len(queries) >= args.n:
            break
    queries = queries[: args.n]
    lens = sorted({len(q) for q in queries})
    print(
        f"{len(queries)} queries, char lengths {lens[0]}..{lens[-1]} (padding is real only if these differ)"
    )

    pipe = BaselinePipeline(
        {"attn_implementation": args.attn, "gpus": {"ids": [0]}}, StageRecorder()
    )
    pipe.load()
    single = torch.cat([pipe.encode_texts([q]).embeddings for q in queries])
    batched = pipe.encode_texts(queries).embeddings
    cos = (single * batched).sum(dim=1)
    print(
        f"attn={args.attn}: cosine(single, padded-batch) mean={cos.mean():.6f} min={cos.min():.6f}"
    )
    verdict = (
        "OK: padding does not change embeddings"
        if cos.min() >= 0.999
        else "BUG: padded queries differ (causal mask?)"
    )
    print(verdict)
    pipe.shutdown()
    return 0 if cos.min() >= 0.999 else 3


if __name__ == "__main__":
    raise SystemExit(main())
