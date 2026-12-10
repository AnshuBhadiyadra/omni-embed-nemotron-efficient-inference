"""Matmul microbenchmark at the real ViT / LLM GEMM shapes: bf16 vs FP8, separate vs packed. DIAGNOSTIC.

Shapes come from the model dir's `config.json` (thinker vision + text configs). M (rows) = median ViT patches and
median LLM tokens per video, from the `gpu_only_time.py` JSON (`--from-diag`) or `--vit-m/--llm-m`.

Modes (y = x @ W^T, x: (m, k) activations, W: (n, k) weights, bf16 output):
  bf16                    torch.mm
  fp8_rowwise             torch._scaled_mm, e4m3 operands, per-row x scales, per-column W scales (W quantized offline)
  fp8_rowwise_with_quant  the same plus the activation amax / scale / cast inside the timed region
  fp8_tensorwise[_with_quant]  one scale per tensor (cuBLASLt path); always measured next to rowwise
An errored row (rowwise on sm_89: pytorch/pytorch#130359, "cutlass cannot initialize") means "no data", never
"FP8 is slow". Vision intermediate sizes not
divisible by 16 (default 3420) get `*_pad16` rows padded to the next multiple of 16.
Timing: CUDA events, 10 warm-up, median of 50.

Usage: python scripts/matmul_bench.py --from-diag results/_diag/<job>-gpu_only_fused.json --out <json>
"""

from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FP8_MAX = 448.0  # float8_e4m3fn


@dataclass(frozen=True)
class Shape:
    name: str
    m: int
    n: int
    k: int
    group: str  # separate | packed | single | pad16


def _pad16(x: int) -> int:
    return -(-x // 16) * 16


def gemm_shapes(cfg: dict, vit_m: int, llm_m: int) -> list[Shape]:
    th = cfg.get("thinker_config", cfg)
    out: list[Shape] = []
    for prefix, m, c in (("vit", vit_m, th["vision_config"]), ("llm", llm_m, th["text_config"])):
        h, inter = int(c["hidden_size"]), int(c["intermediate_size"])
        if prefix == "llm":
            heads = int(c["num_attention_heads"])
            kv = int(c.get("num_key_value_heads", heads)) * (h // heads)
        else:
            kv = h
        out += [
            Shape(f"{prefix}.q", m, h, h, "separate"),
            Shape(f"{prefix}.k", m, kv, h, "separate"),
            Shape(f"{prefix}.v", m, kv, h, "separate"),
            Shape(f"{prefix}.qkv_packed", m, h + 2 * kv, h, "packed"),
            Shape(f"{prefix}.o", m, h, h, "single"),
            Shape(f"{prefix}.gate", m, inter, h, "separate"),
            Shape(f"{prefix}.up", m, inter, h, "separate"),
            Shape(f"{prefix}.gate_up_packed", m, 2 * inter, h, "packed"),
            Shape(f"{prefix}.down", m, h, inter, "single"),
        ]
        if inter % 16:
            p = _pad16(inter)
            out += [
                Shape(f"{prefix}.gate_up_packed_pad16", m, 2 * p, h, "pad16"),
                Shape(f"{prefix}.down_pad16", m, h, p, "pad16"),
            ]
    return out


def medians_from_diag(diag: dict) -> tuple[int, int]:
    v = diag["videos"]
    return (
        int(statistics.median(x["vit_patches"] for x in v)),
        int(statistics.median(x["llm_tokens"] for x in v)),
    )


_PACKS = {"qkv": ("q", "k", "v"), "gate_up": ("gate", "up")}


def summarize_rows(rows: list[dict]) -> dict:
    ms = {(r["name"], r["mode"]): r["ms"] for r in rows if r.get("error") is None and r["ms"]}
    modes = sorted({r["mode"] for r in rows})
    prefixes = sorted({r["name"].split(".")[0] for r in rows})
    packed_gain: dict[str, dict] = {}
    for p in prefixes:
        for pack, parts in _PACKS.items():
            for mode in modes:
                pk = ms.get((f"{p}.{pack}_packed", mode))
                sep = [ms.get((f"{p}.{x}", mode)) for x in parts]
                if pk is None or any(s is None for s in sep):
                    continue
                packed_gain.setdefault(f"{p}.{pack}", {})[mode] = 1.0 - pk / sum(sep)
    fp8_speedup: dict[str, dict] = {}
    for (name, mode), t in ms.items():
        if mode.startswith("fp8") and (name, "bf16") in ms:
            fp8_speedup.setdefault(name, {})[mode] = ms[(name, "bf16")] / t
    errors = [[r["name"], r["mode"], r["error"]] for r in rows if r.get("error") is not None]
    return {"packed_gain": packed_gain, "fp8_speedup": fp8_speedup, "errors": errors}


def _time_ms(fn, warmup: int = 10, iters: int = 50) -> float:
    import torch

    for _ in range(warmup):
        fn()
    times = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        times.append(s.elapsed_time(e))
    return statistics.median(times)


def bench_shape(sh: Shape, device) -> list[dict]:
    import torch

    torch.manual_seed(0)
    x = torch.randn(sh.m, sh.k, device=device, dtype=torch.bfloat16)
    w = torch.randn(sh.n, sh.k, device=device, dtype=torch.bfloat16) * 0.02
    wt = w.t()
    flop = 2.0 * sh.m * sh.n * sh.k
    rows = []

    def add(mode, fn):
        r = {**asdict(sh), "mode": mode, "ms": None, "tflops": None, "error": None}
        try:
            t = _time_ms(fn)
            r["ms"], r["tflops"] = t, flop / (t * 1e-3) / 1e12
        except Exception as e:  # noqa: BLE001 - any failure is recorded as "no data"
            r["error"] = f"{type(e).__name__}: {str(e).splitlines()[0][:300]}"
        rows.append(r)
        return r["error"] is None

    add("bf16", lambda: torch.mm(x, wt))

    f8 = torch.float8_e4m3fn
    # weights quantized offline (outside the timed region): per output column (rowwise) or one scale
    w_amax_col = w.abs().amax(dim=1, keepdim=True).float().clamp(min=1e-12)  # (n, 1)
    sb_row = (w_amax_col / FP8_MAX).t().contiguous()  # (1, n)
    b8_row = (w / sb_row.t()).to(f8).t()  # (k, n), column-major
    sb_t = (w.abs().amax().float().clamp(min=1e-12) / FP8_MAX).reshape(())
    b8_t = (w / sb_t).to(f8).t()
    x_amax_row = x.abs().amax(dim=1, keepdim=True).float().clamp(min=1e-12)
    sa_row = x_amax_row / FP8_MAX  # (m, 1)
    a8_row = (x / sa_row).to(f8)
    sa_t = (x.abs().amax().float().clamp(min=1e-12) / FP8_MAX).reshape(())
    a8_t = (x / sa_t).to(f8)
    bf = torch.bfloat16

    def quant_row():
        s = x.abs().amax(dim=1, keepdim=True).float().clamp(min=1e-12) / FP8_MAX
        return (x / s).to(f8), s

    def quant_t():
        s = (x.abs().amax().float().clamp(min=1e-12) / FP8_MAX).reshape(())
        return (x / s).to(f8), s

    def mm_row_q():
        a, s = quant_row()
        return torch._scaled_mm(a, b8_row, scale_a=s, scale_b=sb_row, out_dtype=bf)

    def mm_t_q():
        a, s = quant_t()
        return torch._scaled_mm(a, b8_t, scale_a=s, scale_b=sb_t, out_dtype=bf)

    add(
        "fp8_rowwise",
        lambda: torch._scaled_mm(a8_row, b8_row, scale_a=sa_row, scale_b=sb_row, out_dtype=bf),
    )
    add("fp8_rowwise_with_quant", mm_row_q)
    # Tensorwise always runs (job 73658: rowwise ran at ~0.5x bf16 on sm_89 with a build lacking sm_89 in
    # arch_list; tensorwise goes through cuBLASLt, a different kernel path).
    add(
        "fp8_tensorwise",
        lambda: torch._scaled_mm(a8_t, b8_t, scale_a=sa_t, scale_b=sb_t, out_dtype=bf),
    )
    add("fp8_tensorwise_with_quant", mm_t_q)
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="bf16 vs FP8 matmul at ViT/LLM shapes (DIAGNOSTIC)")
    ap.add_argument("--model-dir", type=Path, default=ROOT / "omni-embed-nemotron-3b")
    ap.add_argument(
        "--from-diag", type=Path, help="gpu_only_time.py JSON (median vit_patches / llm_tokens)"
    )
    ap.add_argument("--vit-m", type=int)
    ap.add_argument("--llm-m", type=int)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.from_diag:
        vit_m, llm_m = medians_from_diag(json.loads(a.from_diag.read_text()))
    elif a.vit_m and a.llm_m:
        vit_m, llm_m = a.vit_m, a.llm_m
    else:
        ap.error("give --from-diag or both --vit-m and --llm-m")

    import torch

    cfg = json.loads((a.model_dir / "config.json").read_text())
    dev = torch.device("cuda", 0)
    rows = []
    for sh in gemm_shapes(cfg, vit_m, llm_m):
        rows += bench_shape(sh, dev)
        for r in rows[-5:]:
            if r["name"] == sh.name:
                t = f"{r['ms']:.4f} ms {r['tflops']:.1f} TF/s" if r["error"] is None else r["error"]
                print(
                    f"{sh.name:<26} m={sh.m:<6} n={sh.n:<6} k={sh.k:<6} {r['mode']:<26} {t}",
                    flush=True,
                )
        torch.cuda.empty_cache()
    out = {
        "label": "DIAGNOSTIC",
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(dev),
        "capability": list(torch.cuda.get_device_capability(dev)),
        "arch_list": torch.cuda.get_arch_list(),
        "vit_m": vit_m,
        "llm_m": llm_m,
        "rows": rows,
        "summary": summarize_rows(rows),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out["summary"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
