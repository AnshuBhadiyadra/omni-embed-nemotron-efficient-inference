"""NVDEC (torchcodec CUDA) vs CPU decode: speed and pixel/embedding impact on dev videos.

Same frame sampling as the benchmark (qwen_omni_utils: fps 2 via smart_nframes + linspace indices). For each video:
CPU decode (torchcodec +cpu path as in the pipeline, N ffmpeg threads) vs NVDEC decode (device="cuda", frames stay on the GPU),
wall time incl. synchronize, and pixel difference of the decoded uint8 frames (NVDEC vs CPU, after moving to the same device).
With --embed it also pushes both frame sets through `gpu_pre.gpu_pixels` and the model (batch 1) and reports embedding cosine.

Needs the CUDA torchcodec wheel:  PYTHONPATH=$HOME/venvs/nvdec-overlay uv run python scripts/nvdec_bench.py --n 8 [--embed]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]


def sample_indices(path: str, fps: float = 2.0):
    import torch
    from qwen_omni_utils.v2_5 import vision_process as vp
    from torchcodec.decoders import VideoDecoder

    dec = VideoDecoder(path, num_ffmpeg_threads=1)
    vfps, total = dec.metadata.average_fps, dec.metadata.num_frames
    start, end, total = vp.calculate_video_frame_range({"video": path, "fps": fps}, total, vfps)
    n = vp.smart_nframes({"video": path, "fps": fps}, total_frames=total, video_fps=vfps)
    return torch.linspace(start, end, n).round().long().tolist()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--threads", type=int, default=4, help="ffmpeg threads for the CPU path (workers use 4)")
    ap.add_argument("--manifest", default="data_manifests/dev.jsonl")
    ap.add_argument("--dataset-dir", default="dataset/dev")
    ap.add_argument("--embed", action="store_true")
    a = ap.parse_args()

    import torch
    from torchcodec.decoders import VideoDecoder

    print("torchcodec", __import__("torchcodec").__version__, "torch", torch.__version__)
    rows = [json.loads(line) for line in (ROOT / a.manifest).read_text().splitlines() if line.strip()]
    rows = sorted(rows, key=lambda r: r["duration_s"])
    rows = rows[:: max(1, len(rows) // a.n)][: a.n]
    dev = torch.device("cuda")

    # warm up CUDA context + NVDEC
    w = VideoDecoder(str(ROOT / a.dataset_dir / rows[0]["file"]), device="cuda")
    w.get_frames_at(indices=[0, 1])
    torch.cuda.synchronize()

    pipe = None
    if a.embed:
        import yaml

        from omni_embed_fastpath.instrument import StageRecorder
        from omni_embed_fastpath.pipelines.base import get_pipeline

        cfg = yaml.safe_load((ROOT / "configs/bench/fast_gpupre_dev.yaml").read_text())
        pcfg = dict(cfg["pipeline_args"])
        pcfg.update(gpus=cfg["gpus"], video=cfg["video"], audio=cfg["audio"])
        pcfg["fast"] = {"lean": True, "vit_grouped_attention": True}
        pipe = get_pipeline("fast")(pcfg, StageRecorder(sync_timing=False))
        pipe.load()

    tot_cpu = tot_gpu = 0.0
    worst = 0
    for r in rows:
        path = str(ROOT / a.dataset_dir / r["file"])
        idx = sample_indices(path)
        t0 = time.perf_counter()
        cdec = VideoDecoder(path, num_ffmpeg_threads=a.threads)
        cpu = cdec.get_frames_at(indices=idx).data
        t1 = time.perf_counter()
        gdec = VideoDecoder(path, device="cuda")
        gpu = gdec.get_frames_at(indices=idx).data
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        diff = (gpu.cpu().int() - cpu.int()).abs()
        mx, mean = int(diff.max()), float(diff.float().mean())
        frac = float((diff > 2).float().mean())
        worst = max(worst, mx)
        tot_cpu += t1 - t0
        tot_gpu += t2 - t1
        line = (
            f"{r['file'][:-4]} dur={r['duration_s']:.0f}s frames={len(idx)} {tuple(cpu.shape[-2:])} "
            f"cpu({a.threads}t)={t1 - t0:.2f}s nvdec={t2 - t1:.2f}s ({(t1 - t0) / (t2 - t1):.1f}x) | "
            f"pixel max|d|={mx} mean|d|={mean:.3f} frac>2={frac:.3%}"
        )
        if pipe is not None:
            from omni_embed_fastpath.fastpath import gpu_pre

            vopts = {"min_pixels": 6272, "max_pixels": 50176, "use_audio_in_video": False}
            spec = {"kind": "video", "video_path": path, "text": None, "fps": 2, "vopts": vopts, "audio_max_length": 2048000}
            embs = []
            for frames in (cpu, gpu):
                batch, _ = gpu_pre.text_inputs(frames.shape[0], frames.shape[2], frames.shape[3], spec, pipe.processor)
                batch = {k: v.to(dev) for k, v in batch.items()}
                with torch.inference_mode():
                    batch["pixel_values_videos"] = gpu_pre.gpu_pixels(frames.to(dev), pipe.processor.video_processor, vopts)
                    hs = pipe.model(**batch, use_cache=False).logits
                    e = torch.nn.functional.normalize(hs.mean(dim=1).float(), dim=-1)
                embs.append(e)
            line += f" | emb cos(nvdec, cpu)={float(torch.nn.functional.cosine_similarity(embs[0], embs[1]).item()):.5f}"
        print(line)
        del cpu, gpu
    print(f"total cpu({a.threads}t)={tot_cpu:.1f}s nvdec={tot_gpu:.1f}s speedup={tot_cpu / tot_gpu:.2f}x  worst pixel max|d|={worst}")


if __name__ == "__main__":
    main()
