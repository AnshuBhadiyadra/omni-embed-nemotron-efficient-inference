"""Does GPU preprocessing reproduce the baseline's processor batch? (and are the fused ops equal to the originals?)

For N dev videos: baseline CPU batch (`prefetch.prepare`) vs `gpu_pre.worker_prepare` + `gpu_pixels` on the GPU.
Exact keys: input_ids, attention_mask, video_grid_thw, video_second_per_grid. Pixels: max abs / mean abs diff and
cosine of the flattened tensors. With --fused it also compares full-model embeddings with and without fused ops.

  uv run python scripts/check_gpu_pre.py --n 6 [--fused]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--manifest", default="data_manifests/dev.jsonl")
    ap.add_argument("--dataset-dir", default="dataset/dev")
    ap.add_argument("--fused", action="store_true", help="also compare embeddings with fused ops")
    ap.add_argument("--loose-casts", action="store_true", help="fused ops without bf16 cast emulation")
    a = ap.parse_args()

    import torch
    from transformers import AutoProcessor

    from omni_embed_fastpath.fastpath import gpu_pre, prefetch

    rows = [json.loads(line) for line in (ROOT / a.manifest).read_text().splitlines() if line.strip()]
    rows = sorted(rows, key=lambda r: r.get("duration_s", 0))[:: max(1, len(rows) // a.n)][: a.n]
    proc = AutoProcessor.from_pretrained(str(ROOT / "omni-embed-nemotron-3b"), trust_remote_code=True)
    prefetch._W["processor"] = proc
    vopts = {"min_pixels": 6272, "max_pixels": 50176, "use_audio_in_video": False}
    dev = torch.device("cuda")
    worst = 0.0
    for r in rows:
        path = str(ROOT / a.dataset_dir / (r.get("file") or f"{r['video_id']}.mp4"))
        spec = {"kind": "video", "video_path": path, "text": None, "fps": 2, "vopts": vopts, "audio_max_length": 2048000}
        t0 = time.perf_counter()
        base = prefetch.prepare(spec)
        t1 = time.perf_counter()
        new = gpu_pre.worker_prepare({**spec, "gpu_pre": True}, proc)
        t2 = time.perf_counter()
        bb, nb = base["batch"], new["batch"]
        msgs = []
        for k in ("input_ids", "attention_mask", "video_grid_thw", "video_second_per_grid"):
            same = bb[k].shape == nb[k].shape and bool(torch.equal(bb[k].to(nb[k].dtype), nb[k]))
            if not same or bb[k].dtype != nb[k].dtype:
                msgs.append(f"{k}: MISMATCH (dtype {bb[k].dtype} vs {nb[k].dtype})" if same else f"{k}: MISMATCH")
        torch.cuda.synchronize()
        t3 = time.perf_counter()
        with torch.inference_mode():
            px = gpu_pre.gpu_pixels(nb["frames_u8"].to(dev), proc.video_processor, vopts)
            torch.cuda.synchronize()
        t4 = time.perf_counter()
        ref = bb["pixel_values_videos"].to(dev).float()
        if ref.shape != px.shape:
            msgs.append(f"pixels shape {tuple(ref.shape)} vs {tuple(px.shape)}")
            diff = float("nan")
            cos = float("nan")
        else:
            d = (ref - px).abs()
            diff = float(d.max())
            cos = float(torch.nn.functional.cosine_similarity(ref.flatten(), px.flatten(), dim=0))
            worst = max(worst, diff)
            msgs.append(f"pixel max|d|={diff:.4f} mean|d|={float(d.mean()):.6f} cos={cos:.8f}")
        print(
            f"{r['video_id']} frames={tuple(nb['frames_u8'].shape)} tokens={base['counts'][0]['video']} "
            f"cpu_baseline={t1 - t0:.2f}s worker(decode+text)={t2 - t1:.2f}s gpu_pixels={t4 - t3:.3f}s | " + "; ".join(msgs)
        )
    print(f"worst pixel max|d| over {len(rows)} videos: {worst:.4f} (normalized units; one uint8 level is ~{1 / 255 / 0.27:.4f})")

    if a.fused:
        from omni_embed_fastpath.fastpath import fused_ops
        from omni_embed_fastpath.pipelines.base import MediaItem, Modality, get_pipeline

        cfg = {
            "attn_implementation": "flash_attention_2",
            "fast": {"lean": True, "vit_grouped_attention": True},
            "video": {"fps": 2, "min_pixels": 6272, "max_pixels": 50176},
            "audio": {"enabled": True, "max_length": 2048000},
            "gpus": {"ids": [0]},
        }
        from omni_embed_fastpath.instrument import StageRecorder

        pipe = get_pipeline("fast")(cfg, StageRecorder(sync_timing=False))
        pipe.load()
        items = [MediaItem(video_id=r["video_id"], video_path=str(ROOT / a.dataset_dir / (r.get("file") or f"{r['video_id']}.mp4")), text=None) for r in rows[:3]]
        pipe.encode_videos(items, Modality.VIDEO)  # warm
        t = time.perf_counter()
        e0 = pipe.encode_videos(items, Modality.VIDEO).embeddings.float()
        torch.cuda.synchronize()
        print(f"unfused pass {time.perf_counter() - t:.1f}s")
        fused_ops.patch(exact_casts=not a.loose_casts)
        for _ in range(2):  # first call compiles
            t = time.perf_counter()
            e1 = pipe.encode_videos(items, Modality.VIDEO).embeddings.float()
            print(f"fused pass {time.perf_counter() - t:.1f}s")
        cos = torch.nn.functional.cosine_similarity(e0, e1, dim=-1)
        print(f"fused vs unfused embeddings: cosine min={float(cos.min()):.6f} mean={float(cos.mean()):.6f}")


if __name__ == "__main__":
    main()
