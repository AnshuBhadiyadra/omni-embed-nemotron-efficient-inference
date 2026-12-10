"""SageAttention on the LLM attention: kernel speed/error on real q/k/v, and embedding cosine. DIAGNOSTIC.

Reported numbers come from `benchmark/`; this script picks the kernel variant and checks the plumbing.

1. Prepare `--limit` dev videos inline (CPU), as `gpu_only_time.py` does.
2. Capture real LLM q/k/v ([1, 16, L, 128] / [1, 2, L, 128], after rotary) at layers `--layers` for the
   shortest, median and longest video (by LLM tokens).
3. Kernel table per captured call: FA2 (bf16) and each Sage variant vs an fp32 reference (memory-efficient sdpa,
   k/v repeated to 16 heads): cosine, max |err|, relative L2; CUDA-event median of 20 after 5 warm-ups.
4. End to end: every video with the base attention (FA2; Sage gated off by min_seq_len) and with each variant:
   embedding cosine vs base, summed GPU forward time and LLM stage time (sync timing; last of 2 repeats).
   `STATS` must show 36 Sage calls per video (one per LLM layer) and no fallback for documents.

Usage: python scripts/sage_check.py --config configs/bench/fast_gpupre_fused_packed_dev.yaml --limit 12 \
         --out results/_diag/<job>-sage_check.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

# name -> (kernel, kwargs)
VARIANTS: dict[str, tuple[str, dict]] = {
    "sage2_fp8": ("fp8_cuda", {}),  # sm89 default in sageattn(): per_thread, pv_accum fp32+fp16
    "sage2_fp8_pv32": ("fp8_cuda", {"pv_accum_dtype": "fp32+fp32"}),
    "sage2_fp8_warp": ("fp8_cuda", {"qk_quant_gran": "per_warp"}),
    "sage2_fp16pv": ("fp16_cuda", {"pv_accum_dtype": "fp32"}),
    "sage_triton": ("fp16_triton", {}),
}


def err_stats(out, ref) -> dict:
    o, r = out.float().flatten(), ref.float().flatten()
    import torch.nn.functional as F

    return {
        "cosine": float(F.cosine_similarity(o, r, dim=0)),
        "max_abs": float((o - r).abs().max()),
        "rel_l2": float((o - r).norm() / r.norm()),
    }


def time_ms(fn, warm=5, iters=20) -> float:
    import torch

    for _ in range(warm):
        fn()
    ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts)


def main(argv=None) -> int:
    import torch
    import torch.nn.functional as F
    import yaml

    from benchmark.run import apply_overrides
    from benchmark.workloads import build_workload
    from omni_embed_fastpath.fastpath import sage_attention as sa
    from omni_embed_fastpath.instrument import LLM, StageRecorder
    from omni_embed_fastpath.pipelines.base import get_pipeline

    ap = argparse.ArgumentParser(description="SageAttention check on the LLM (DIAGNOSTIC)")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument("--layers", default="0,18,35")
    # sage2_fp16pv runs the _qattn_sm80 extension, which crashes on L40S builds (thu-ml/SageAttention#360):
    # opt-in only, last, since an illegal instruction kills the CUDA context.
    ap.add_argument("--variants", default="sage2_fp8,sage2_fp8_pv32,sage2_fp8_warp,sage_triton")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--set", action="append", default=[], metavar="a.b=v")
    a = ap.parse_args(argv)
    layers = [int(x) for x in a.layers.split(",")]
    variants = [v for v in a.variants.split(",") if v]

    cfg = apply_overrides(yaml.safe_load(a.config.read_text()), a.set)
    cfg["workload"]["limit"] = a.limit
    pa = cfg.setdefault("pipeline_args", {})
    fast = pa.setdefault("fast", {})
    fast["overlap"] = None
    fast["sage_attention"] = {"kernel": "reference", "min_seq_len": 10**9}  # routed, gated off
    wl = build_workload(cfg["workload"])
    rec = StageRecorder(sync_timing=False)
    pipe_cfg = dict(pa)
    pipe_cfg.update(
        gpus=cfg.get("gpus", {"ids": [0]}), video=cfg.get("video", {}), audio=cfg.get("audio", {})
    )
    pipe = get_pipeline(cfg["pipeline"])(pipe_cfg, rec)
    pipe.load()
    import sageattention

    report: dict = {
        "config": str(a.config),
        "sageattention": getattr(sageattention, "__version__", "?"),
        "sageattention_file": sageattention.__file__,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
    }

    items = wl.items()
    prepared = list(pipe._results([pipe._spec("video", it) for it in items]))
    lens = [int(r["batch"]["input_ids"].shape[-1]) for r in prepared]
    order = sorted(range(len(prepared)), key=lambda i: lens[i])
    picks = sorted({order[0], order[len(order) // 2], order[-1]})
    print(f"prepared {len(prepared)} videos; LLM tokens {min(lens)}..{max(lens)}", flush=True)

    # ---- 2. capture real q/k/v
    captured: list[dict] = []
    layer_of = {}
    from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import Qwen2_5OmniAttention

    for mod in pipe.model.modules():
        if isinstance(mod, Qwen2_5OmniAttention):
            layer_of[id(mod)] = mod.layer_idx

    def recorder(module, q, k, v, attention_mask, scaling=None, **kw):
        li = layer_of.get(id(module))
        if attention_mask is None and li in layers:
            captured[-1]["calls"].append(
                {"layer": li, "q": q.clone(), "k": k.clone(), "v": v.clone(), "scale": scaling}
            )
        return sa.call_base(module, q, k, v, attention_mask, scaling=scaling, **kw)

    from transformers.modeling_utils import AttentionInterface

    AttentionInterface.register(sa.KEY, recorder)
    for i in picks:
        captured.append({"video": items[i].video_id, "tokens": lens[i], "calls": []})
        pipe._forward(prepared[i]["batch"])
    AttentionInterface.register(sa.KEY, sa.sage_forward)

    # ---- 3. kernel table
    from flash_attn import flash_attn_func

    kern_rows = []
    for c in captured:
        for call in c["calls"]:
            q, k, v, sc = call["q"], call["k"], call["v"], call["scale"]
            rep = q.shape[1] // k.shape[1]
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION):
                ref = F.scaled_dot_product_attention(
                    q.float(),
                    k.float().repeat_interleave(rep, 1),
                    v.float().repeat_interleave(rep, 1),
                    scale=sc,
                )
            qn, kn, vn = (t.transpose(1, 2).contiguous() for t in (q, k, v))

            def fa2(qn=qn, kn=kn, vn=vn, sc=sc):
                return flash_attn_func(qn, kn, vn, softmax_scale=sc, causal=False)

            row = {"video": c["video"], "tokens": c["tokens"], "layer": call["layer"]}
            row["fa2"] = {**err_stats(fa2().transpose(1, 2), ref), "ms": time_ms(fa2)}
            for name in variants:
                kname, kw = VARIANTS[name]
                try:
                    fn = sa.resolve_kernel(kname)

                    def run(fn=fn, kw=kw, q=q, k=k, v=v, sc=sc):
                        return fn(q, k, v, tensor_layout="HND", is_causal=False, sm_scale=sc, **kw)

                    row[name] = {**err_stats(run(), ref), "ms": time_ms(run)}
                    row[name]["speedup_vs_fa2"] = row["fa2"]["ms"] / row[name]["ms"]
                except Exception as e:  # noqa: BLE001 - record and continue
                    row[name] = {"error": f"{type(e).__name__}: {e}"}
            kern_rows.append(row)
            print(json.dumps(row), flush=True)
    report["kernels"] = kern_rows
    captured.clear()
    torch.cuda.empty_cache()

    # ---- 4. end to end
    def pass_(label: str) -> dict:
        out = {}
        for _rep in range(2):
            sa.reset_stats()
            embs, gpu_s, llm_s = [], 0.0, 0.0
            for r in prepared:
                rec.reset()
                rec.sync_timing = True
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                embs.append(pipe._forward(r["batch"]))
                torch.cuda.synchronize()
                gpu_s += time.perf_counter() - t0
                rec.sync_timing = False
                llm_s += rec.totals().get(LLM, 0.0)
            out = {"emb": torch.cat(embs), "gpu_s": gpu_s, "llm_s": llm_s, "stats": dict(sa.STATS)}
        print(
            f"{label}: gpu {out['gpu_s']:.2f}s llm {out['llm_s']:.2f}s {out['stats']}", flush=True
        )
        return out

    e2e = {}
    sa._STATE["min_seq_len"] = 10**9
    base = pass_("fa2")
    e2e["fa2"] = {k: v for k, v in base.items() if k != "emb"}
    for name in variants:
        kname, kw = VARIANTS[name]
        sa._STATE.update(kernel=kname, kwargs=kw, min_seq_len=1024)
        sa._KERNEL = None
        try:
            r = pass_(name)
        except Exception as e:  # noqa: BLE001
            e2e[name] = {"error": f"{type(e).__name__}: {e}"}
            continue
        cos = (r["emb"] * base["emb"]).sum(-1).float()
        e2e[name] = {
            "gpu_s": r["gpu_s"],
            "llm_s": r["llm_s"],
            "stats": r["stats"],
            "gpu_speedup": base["gpu_s"] / r["gpu_s"],
            "llm_speedup": base["llm_s"] / r["llm_s"],
            "cos_min": float(cos.min()),
            "cos_mean": float(cos.mean()),
            "cos_per_video": {it.video_id: float(c) for it, c in zip(items, cos)},
        }
    report["e2e"] = e2e
    report["videos"] = [{"id": it.video_id, "llm_tokens": n} for it, n in zip(items, lens)]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1))
    print(f"wrote {a.out}")
    pipe.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
