"""GPU-only time per video (H2D + GPU preprocess + ViT + LLM + pool), with SM clock, power and throttle reasons.
DIAGNOSTIC: sizes work, never quoted as throughput (reported numbers come from `benchmark/`).

All `--limit` inputs are decoded and tokenized first (inline, CPU); then the forwards run back to back so the
GPU stays loaded and the clocks/power reflect a busy pipeline. Each forward runs with `sync_timing` on (CUDA
syncs at stage edges); a pynvml thread samples every 50 ms. Only the last repeat is kept (the first absorbs
`torch.compile`).

Usage: python scripts/gpu_only_time.py --config configs/bench/fast_gpupre_fused_dev.yaml --limit 20 \
         --repeats 2 --out results/_diag/<job>-gpu_only.json [--set pipeline_args.fast.fused_ops=false]
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

# NVML clocks-event (throttle) reason bits, nvml.h `nvmlClocksEventReason*` / `nvmlClocksThrottleReason*`.
# GPU idle (0x1) is not a limit and is left out.
THROTTLE_BITS = {
    0x2: "applications_clocks_setting",
    0x4: "sw_power_cap",
    0x8: "hw_slowdown",
    0x10: "sync_boost",
    0x20: "sw_thermal_slowdown",
    0x40: "hw_thermal_slowdown",
    0x80: "hw_power_brake_slowdown",
    0x100: "display_clock_setting",
}


def summarize(samples: list[tuple[float, int, float, int]], t0: float, t1: float) -> dict:
    """samples: (time, SM MHz, watts, throttle bitmask); window [t0, t1] inclusive."""
    win = [s for s in samples if t0 <= s[0] <= t1]
    if not win:
        return dict.fromkeys(
            ("sm_mhz_mean", "sm_mhz_min", "power_w_mean", "power_w_max", "throttle_reasons")
        )
    mask = 0
    for s in win:
        mask |= int(s[3])
    return {
        "sm_mhz_mean": statistics.fmean(s[1] for s in win),
        "sm_mhz_min": min(s[1] for s in win),
        "power_w_mean": statistics.fmean(s[2] for s in win),
        "power_w_max": max(s[2] for s in win),
        "throttle_reasons": [name for bit, name in sorted(THROTTLE_BITS.items()) if mask & bit],
    }


class NvmlSampler(threading.Thread):
    def __init__(self, device_index: int = 0, interval_s: float = 0.05):
        super().__init__(daemon=True)
        import pynvml

        self.nv = pynvml
        pynvml.nvmlInit()
        self.h = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        self.reasons = (
            getattr(pynvml, "nvmlDeviceGetCurrentClocksEventReasons", None)
            or pynvml.nvmlDeviceGetCurrentClocksThrottleReasons
        )
        self.interval_s = interval_s
        self.samples: list[tuple[float, int, float, int]] = []
        self._halt = threading.Event()

    def run(self) -> None:
        nv, h = self.nv, self.h
        while not self._halt.is_set():
            self.samples.append(
                (
                    time.perf_counter(),
                    nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM),
                    nv.nvmlDeviceGetPowerUsage(h) / 1000.0,
                    int(self.reasons(h)),
                )
            )
            self._halt.wait(self.interval_s)

    def stop(self) -> None:
        self._halt.set()
        self.join()


def _median(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def main(argv=None) -> int:
    import torch
    import yaml

    from benchmark.run import apply_overrides
    from benchmark.workloads import build_workload
    from omni_embed_fastpath.instrument import LLM, POOL, PREPROCESS, TRANSFER, VIT, StageRecorder
    from omni_embed_fastpath.pipelines.base import get_pipeline

    ap = argparse.ArgumentParser(description="GPU-only per-video timing with clocks (DIAGNOSTIC)")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--set", action="append", default=[], metavar="a.b=v")
    a = ap.parse_args(argv)

    cfg = apply_overrides(yaml.safe_load(a.config.read_text()), a.set)
    cfg["workload"]["limit"] = a.limit
    pa = cfg.setdefault("pipeline_args", {})
    pa.setdefault("fast", {})["overlap"] = (
        None  # inline decode: all inputs are prepared before timing
    )
    wl = build_workload(cfg["workload"])
    rec = StageRecorder(sync_timing=False)
    pipe_cfg = dict(pa)
    pipe_cfg["gpus"] = cfg.get("gpus", {"ids": [0]})
    pipe_cfg["video"] = cfg.get("video", {})
    pipe_cfg["audio"] = cfg.get("audio", {})
    pipe = get_pipeline(cfg["pipeline"])(pipe_cfg, rec)
    pipe.load()
    dev = pipe.device_ids[0] if pipe.device_ids else 0

    items = wl.items()
    t_prep = time.perf_counter()
    prepared = list(pipe._results([pipe._spec("video", it) for it in items]))
    prep_s = time.perf_counter() - t_prep
    print(f"prepared {len(prepared)} videos in {prep_s:.1f}s (CPU, inline)", flush=True)

    sampler = NvmlSampler(dev)
    sampler.start()
    rows = []
    for rep in range(a.repeats):
        rows = []
        for it, r in zip(items, prepared):
            rec.reset()
            rec.sync_timing = True
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            pipe._forward(r["batch"])
            torch.cuda.synchronize(dev)
            t1 = time.perf_counter()
            rec.sync_timing = False
            tot = rec.totals()
            b = r["batch"]
            grid = b["video_grid_thw"]
            rows.append(
                {
                    "id": it.video_id,
                    "frames": int(b["frames_u8"].shape[0])
                    if "frames_u8" in b
                    else int(grid[0, 0]) * 2,
                    "vit_patches": int(grid.prod(dim=-1).sum()),
                    "llm_tokens": int(b["input_ids"].shape[-1]),
                    "gpu_s": t1 - t0,
                    "vit_s": tot.get(VIT),
                    "llm_s": tot.get(LLM),
                    "preprocess_s": tot.get(PREPROCESS),
                    "transfer_s": tot.get(TRANSFER),
                    "pool_s": tot.get(POOL),
                    "_t": (t0, t1),
                }
            )
        print(f"repeat {rep}: sum gpu_s {sum(x['gpu_s'] for x in rows):.2f}", flush=True)
    sampler.stop()
    for x in rows:
        x["clocks"] = summarize(sampler.samples, *x.pop("_t"))
    whole = summarize(sampler.samples, sampler.samples[0][0], sampler.samples[-1][0])
    summary = {
        "n_videos": len(rows),
        "median_gpu_s": _median(x["gpu_s"] for x in rows),
        "median_vit_s": _median(x["vit_s"] for x in rows),
        "median_llm_s": _median(x["llm_s"] for x in rows),
        "median_preprocess_s": _median(x["preprocess_s"] for x in rows),
        "median_vit_patches": _median(x["vit_patches"] for x in rows),
        "median_llm_tokens": _median(x["llm_tokens"] for x in rows),
        "sum_gpu_s": sum(x["gpu_s"] for x in rows),
        "clocks_all_repeats": whole,
    }
    out = {
        "label": "DIAGNOSTIC",
        "config": str(a.config),
        "overrides": a.set,
        "fused_ops": bool((pa.get("fast") or {}).get("fused_ops", False)),
        "repeats": a.repeats,
        "kept_repeat": a.repeats - 1,
        "prepare_s": prep_s,
        "videos": rows,
        "summary": summary,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(summary, indent=1))
    pipe.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
