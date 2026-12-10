"""FP8 tensorwise MLP gate/up (`fast.fp8_mlp`): embedding cosine and GPU time per variant. DIAGNOSTIC.

Reported numbers come from `benchmark/`; this script picks the variant (targets, dynamic vs static scale,
fast accumulation) before a harness dev run, (accuracy first).

1. Prepare `--limit + --calib` dev videos inline (CPU), as `sage_check.py` does. The first `--limit` are the
   evaluation set, the next `--calib` only calibrate static scales (disjoint).
2. Patch the model with `fast.fp8_mlp` (dynamic, all targets) and switch variants at run time:
   `bf16` (fp8 off: the original modules), `llm`, `vit`, `both` (dynamic), `both_static` (per-layer amax from the
   calibration videos, `--margin`), `both_fastacc` (use_fast_accum), `*_sqNN` (SmoothQuant alpha 0.NN, per-channel
   amax from the calibration videos, dynamic scale).
3. Per variant: every evaluation video's embedding cosine vs bf16 (min/mean), summed GPU forward time and ViT /
   LLM stage time (sync timing, last of 2 repeats), and `STATS`.
4. Per-layer activation amax (calibration) is saved; `--save-scales` writes it as a `fast.fp8_mlp.scales` file.

Usage: python scripts/fp8_check.py --config configs/bench/fast_gpupre_fused_packed_dev.yaml --limit 12 --calib 12 \
         --out results/_diag/<job>-fp8_check.json [--save-scales results/_diag/<job>-fp8_scales.json]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

# name -> (enabled targets, static scale?, fast_accum, SmoothQuant alpha or None[, weight scale])
VARIANTS: dict[str, tuple] = {
    "llm": (("llm",), False, False, None),
    "vit": (("vit",), False, False, None),
    "both": (("llm", "vit"), False, False, None),
    "both_static": (("llm", "vit"), True, False, None),
    "both_fastacc": (("llm", "vit"), False, True, None),
    "llm_sq50": (("llm",), False, False, 0.5),
    "vit_sq50": (("vit",), False, False, 0.5),
    "both_sq50": (("llm", "vit"), False, False, 0.5),
    "both_sq75": (("llm", "vit"), False, False, 0.75),
    # per-output-channel weight scales (applied in the SwiGLU kernel)
    "vit_wch": (("vit",), False, False, None, "channel"),
    "llm_wch": (("llm",), False, False, None, "channel"),
    "both_wch": (("llm", "vit"), False, False, None, "channel"),
    "both_wch_static": (("llm", "vit"), True, False, None, "channel"),
}


def main(argv=None) -> int:
    import numpy as np
    import torch
    import yaml

    from benchmark.run import apply_overrides
    from benchmark.workloads import build_workload
    from omni_embed_fastpath.fastpath import fp8_mlp as fm
    from omni_embed_fastpath.instrument import LLM, VIT, StageRecorder
    from omni_embed_fastpath.pipelines.base import get_pipeline

    ap = argparse.ArgumentParser(description="FP8 MLP gate/up check (DIAGNOSTIC)")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument("--calib", type=int, default=12)
    ap.add_argument("--margin", type=float, default=1.0)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--save-scales", type=Path)
    ap.add_argument("--set", action="append", default=[], metavar="a.b=v")
    a = ap.parse_args(argv)
    variants = [v for v in re.split(r"[,:]", a.variants) if v]  # ":" survives sbatch --export

    cfg = apply_overrides(yaml.safe_load(a.config.read_text()), a.set)
    cfg["workload"]["limit"] = a.limit + a.calib
    pa = cfg.setdefault("pipeline_args", {})
    fast = pa.setdefault("fast", {})
    fast["overlap"] = None
    fast["fp8_mlp"] = {"targets": ["llm", "vit"], "scale": "dynamic"}
    wl = build_workload(cfg["workload"])
    rec = StageRecorder(sync_timing=False)
    pipe_cfg = dict(pa)
    pipe_cfg.update(
        gpus=cfg.get("gpus", {"ids": [0]}), video=cfg.get("video", {}), audio=cfg.get("audio", {})
    )
    pipe = get_pipeline(cfg["pipeline"])(pipe_cfg, rec)
    pipe.load()
    mods = [m for m in pipe.model.modules() if isinstance(m, fm.FP8MLP)]
    report: dict = {
        "config": str(a.config),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "layers": {t: sum(m.target == t for m in mods) for t in fm.TARGETS},
        "margin": a.margin,
    }

    items = wl.items()
    prepared = list(pipe._results([pipe._spec("video", it) for it in items]))
    ev, cal = prepared[: a.limit], prepared[a.limit :]
    ev_items, cal_items = items[: a.limit], items[a.limit :]
    lens = [int(r["batch"]["input_ids"].shape[-1]) for r in prepared]
    print(f"prepared {len(ev)} eval + {len(cal)} calib videos; LLM tokens {min(lens)}..{max(lens)}")

    # ---- calibration (dynamic, all targets, record amax)
    fm._STATE.update(enabled=("llm", "vit"), record=True, record_channels=True)
    for r in cal:
        pipe._forward(r["batch"])
    fm._STATE.update(record=False, record_channels=False)
    amax = fm.amax_dict()
    channels = {k: v.float().cpu().numpy() for k, v in fm.CH_AMAX.items()}
    fm.AMAX.clear()
    fm.CH_AMAX.clear()
    # outlier measure per layer: max channel amax / median channel amax (normed input)
    report["channel_max_over_median"] = {
        k: float(v.max() / max(float(np.median(v)), 1e-12)) for k, v in channels.items()
    }
    report["calib_videos"] = [it.video_id for it in cal_items]
    report["amax"] = amax
    if a.save_scales:
        a.save_scales.parent.mkdir(parents=True, exist_ok=True)
        a.save_scales.write_text(
            json.dumps({"calib_videos": report["calib_videos"], "amax": amax}, indent=1)
        )
        np.savez(a.save_scales.with_suffix(".channels.npz"), **channels)
    # amax seen on the eval videos (dynamic), to show how often static scales would saturate
    fm._STATE["record"] = True
    for r in ev:
        pipe._forward(r["batch"])
    fm._STATE["record"] = False
    ev_amax = fm.amax_dict()
    fm.AMAX.clear()
    report["amax_eval_over_calib"] = {k: ev_amax[k] / amax[k] for k in amax if amax[k] > 0}

    def set_variant(targets, static, fast_accum, alpha, weight_scale="tensor"):
        fm._STATE.update(enabled=targets, fast_accum=fast_accum)
        for m in mods:
            m.per_channel = weight_scale == "channel"
            if alpha is None:
                m.unsmooth()
            else:
                m.smooth(torch.as_tensor(channels[m.name]), alpha)
            if static:
                m.set_static(amax[m.name], a.margin)
            else:
                m.s = m.inv_s = None

    def pass_(label: str) -> dict:
        out = {}
        for _rep in range(2):
            fm.reset_stats()
            embs, gpu_s, llm_s, vit_s = [], 0.0, 0.0, 0.0
            for r in ev:
                rec.reset()
                rec.sync_timing = True
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                embs.append(pipe._forward(r["batch"]))
                torch.cuda.synchronize()
                gpu_s += time.perf_counter() - t0
                rec.sync_timing = False
                tot = rec.totals()
                llm_s += tot.get(LLM, 0.0)
                vit_s += tot.get(VIT, 0.0)
            out = {
                "emb": torch.cat(embs),
                "gpu_s": gpu_s,
                "vit_s": vit_s,
                "llm_s": llm_s,
                "stats": dict(fm.STATS),
            }
        print(
            f"{label}: gpu {out['gpu_s']:.2f}s vit {out['vit_s']:.2f}s llm {out['llm_s']:.2f}s {out['stats']}",
            flush=True,
        )
        return out

    e2e = {}
    set_variant((), False, False, None)
    base = pass_("bf16")
    e2e["bf16"] = {k: v for k, v in base.items() if k != "emb"}
    for name in variants:
        try:
            set_variant(*VARIANTS[name])
            r = pass_(name)
        except Exception as e:  # noqa: BLE001 - record and continue
            e2e[name] = {"error": f"{type(e).__name__}: {e}"}
            print(f"{name}: {e2e[name]['error']}", flush=True)
            continue
        cos = (r["emb"] * base["emb"]).sum(-1).float()
        e2e[name] = {
            "gpu_s": r["gpu_s"],
            "vit_s": r["vit_s"],
            "llm_s": r["llm_s"],
            "stats": r["stats"],
            "gpu_speedup": base["gpu_s"] / r["gpu_s"],
            "vit_speedup": base["vit_s"] / r["vit_s"],
            "llm_speedup": base["llm_s"] / r["llm_s"],
            "cos_min": float(cos.min()),
            "cos_mean": float(cos.mean()),
            "cos_per_video": {it.video_id: float(c) for it, c in zip(ev_items, cos)},
        }
        print(f"  cos min {e2e[name]['cos_min']:.5f} mean {e2e[name]['cos_mean']:.5f}", flush=True)
    report["e2e"] = e2e
    report["videos"] = [{"id": it.video_id, "llm_tokens": n} for it, n in zip(items, lens)]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1))
    print(f"wrote {a.out}")
    pipe.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
