"""Smoke test: embed 1 text + 1 video (+ its audio) with the baseline pipeline; check the bidirectional-attention risk.

Runs only if prerequisites are met (complete model dir, CUDA GPU, a video). Prints MEASURED load time and
GPU memory (never estimates). Usage: uv run python scripts/smoke_test.py [--video path.mp4] [--attn sdpa]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def first_video() -> str | None:
    man = ROOT / "data_manifests" / "dev.jsonl"
    if man.exists():
        for line in man.read_text().splitlines():
            r = json.loads(line)
            f = ROOT / "dataset" / "dev" / r.get("file", f"{r['video_id']}.mp4")
            if f.exists():
                return str(f)
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=None)
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--max-pixels", type=int, default=64 * 28 * 28)
    args = ap.parse_args()

    import check_env

    check_env.check_model()
    import torch

    problems = [d for s, n, d in check_env.results if s == "FAIL"]
    if not torch.cuda.is_available():
        problems.append("no CUDA GPU available")
    video = args.video or first_video()
    if not video:
        problems.append("no video: pass --video or download the dev dataset")
    if problems:
        print("SMOKE TEST NOT RUN, prerequisites missing:\n  " + "\n  ".join(problems))
        return 3

    from omni_embed_fastpath.instrument import StageRecorder
    from omni_embed_fastpath.pipelines.base import MediaItem, Modality, get_pipeline

    rec = StageRecorder()
    pipe = get_pipeline("baseline")({"gpus": {"ids": [0]}, "attn_implementation": args.attn, "video": {"fps": 2, "max_pixels": args.max_pixels}}, rec)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    pipe.load()
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    print(f"model load: {load_s:.1f}s; GPU mem allocated after load: {torch.cuda.memory_allocated() / 2**30:.2f} GiB; peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")

    t = pipe.encode_texts(["a person cooking in a kitchen"])
    v = pipe.encode_videos([MediaItem("smoke", video)], Modality.VIDEO)
    a = pipe.encode_videos([MediaItem("smoke", video)], Modality.AUDIO)
    torch.cuda.synchronize()
    for name, o in (("text", t), ("video", v), ("audio", a)):
        e = o.embeddings
        print(f"{name}: shape {tuple(e.shape)}, norm {float(e.norm(dim=-1)[0]):.4f}, tokens {o.token_counts[0]}, finite {bool(torch.isfinite(e).all())}")
    print(f"text-video cosine {float(t.embeddings @ v.embeddings.T):.4f}, text-audio cosine {float(t.embeddings @ a.embeddings.T):.4f}")
    print(f"peak GPU mem during encode: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")

    # Bidirectional-attention check: with causal attention, changing the LAST token cannot change earlier
    # hidden states; with bidirectional attention it must.
    tok = pipe.processor.tokenizer
    ids = tok("passage: the quick brown fox jumps over the lazy dog", return_tensors="pt").input_ids.to(pipe.device)
    ids2 = ids.clone()
    ids2[0, -1] = (ids2[0, -1] + 1) % 1000
    with torch.inference_mode():
        h1 = pipe.model(input_ids=ids, attention_mask=torch.ones_like(ids), output_hidden_states=True).hidden_states[-1]
        h2 = pipe.model(input_ids=ids2, attention_mask=torch.ones_like(ids2), output_hidden_states=True).hidden_states[-1]
    diff_early = float((h1[0, 0].float() - h2[0, 0].float()).abs().max())
    print(f"bidirectional check: max |dh(first token)| after changing last token = {diff_early:.4e} -> "
          + ("BIDIRECTIONAL (ok)" if diff_early > 1e-3 else "CAUSAL: attention override NOT effective (BUG RISK)"))
    import transformers

    print(f"torch {torch.__version__} cuda {torch.version.cuda}, transformers {transformers.__version__}, attn {args.attn}")
    return 0 if diff_early > 1e-3 else 4


if __name__ == "__main__":
    raise SystemExit(main())
