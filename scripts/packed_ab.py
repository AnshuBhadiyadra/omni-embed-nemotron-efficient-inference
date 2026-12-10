"""Packed vs separate GEMM, interleaved A/B rounds (bf16). DIAGNOSTIC.

Why: in job 73658 the bf16 `vit.qkv_packed` row moved 21 % between two runs at the same shape (power capping on
the L40S), so `matmul_bench.py`'s one-shot rows cannot resolve a 5 % packing gain. Here each round times the
separate GEMMs (sum of q, k, v or gate, up) and the packed GEMM back to back, alternating which goes first, and
records the SM clock. The answer is the median per-round gain with its p10-p90 spread.

gain = 1 - packed_ms / sum(separate_ms); > 0 means packed is faster.

Usage: python scripts/packed_ab.py --from-diag results/_diag/<job>-gpu_only_fused.json --out <json> [--rounds 30]
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.matmul_bench import _PACKS, _time_ms, gemm_shapes, medians_from_diag


def round_order(r: int) -> tuple[str, str]:
    return ("separate", "packed") if r % 2 == 0 else ("packed", "separate")


def _quantile(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    i = q * (len(xs) - 1)
    lo, hi = int(i), min(int(i) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def summarize_gains(rounds: list[dict]) -> dict:
    g = [1.0 - r["packed_ms"] / r["separate_ms"] for r in rounds]
    if not g:
        return {"n_rounds": 0, "gain_median": None, "gain_p10": None, "gain_p90": None,
                "share_rounds_packed_faster": None}  # fmt: skip
    return {
        "n_rounds": len(g),
        "gain_median": statistics.median(g),
        "gain_p10": _quantile(g, 0.10),
        "gain_p90": _quantile(g, 0.90),
        "share_rounds_packed_faster": sum(x > 0 for x in g) / len(g),
    }


def _ab_rounds(x, ws, n_rounds: int, iters: int, sm_mhz) -> list[dict]:
    """Time sum(separate x @ w.T) and the packed x @ cat(ws).T back to back, alternating order."""
    import torch

    wp = torch.cat(ws, dim=0)
    fns = {
        "separate": lambda: sum(_time_ms(lambda w=w: torch.mm(x, w.t()), 5, iters) for w in ws),
        "packed": lambda: _time_ms(lambda: torch.mm(x, wp.t()), 5, iters),
    }
    rounds = []
    for r in range(n_rounds):
        row = {"round": r, "order": list(round_order(r)), "sm_mhz": sm_mhz()}
        for which in round_order(r):
            row[f"{which}_ms"] = fns[which]()
        rounds.append(row)
    return rounds


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="packed vs separate GEMM, interleaved rounds (DIAGNOSTIC)"
    )
    ap.add_argument("--model-dir", type=Path, default=ROOT / "omni-embed-nemotron-3b")
    ap.add_argument(
        "--from-diag", type=Path, required=True, help="gpu_only_time.py JSON (median M)"
    )
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument(
        "--iters", type=int, default=20, help="timed iterations per GEMM per round (median)"
    )
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)

    import pynvml
    import torch

    vit_m, llm_m = medians_from_diag(json.loads(a.from_diag.read_text()))
    cfg = json.loads((a.model_dir / "config.json").read_text())
    shapes = {s.name: s for s in gemm_shapes(cfg, vit_m, llm_m)}
    dev = torch.device("cuda", 0)
    pynvml.nvmlInit()
    h = pynvml.nvmlDeviceGetHandleByIndex(0)
    results = {}
    for prefix in ("vit", "llm"):
        for pack, parts in _PACKS.items():
            torch.manual_seed(0)
            sep = [shapes[f"{prefix}.{p}"] for p in parts]
            pk = shapes[f"{prefix}.{pack}_packed"]
            x = torch.randn(pk.m, pk.k, device=dev, dtype=torch.bfloat16)
            ws = [torch.randn(s.n, s.k, device=dev, dtype=torch.bfloat16) * 0.02 for s in sep]
            rounds = _ab_rounds(
                x,
                ws,
                a.rounds,
                a.iters,
                lambda: pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM),
            )
            key = f"{prefix}.{pack}"
            results[key] = {"m": pk.m, "k": pk.k, "n_packed": pk.n, "n_separate": [s.n for s in sep],
                            "rounds": rounds, "summary": summarize_gains(rounds)}  # fmt: skip
            s = results[key]["summary"]
            print(f"{key:<12} gain median {s['gain_median']:+.3f}  p10 {s['gain_p10']:+.3f}  "
                  f"p90 {s['gain_p90']:+.3f}  packed faster in {s['share_rounds_packed_faster']:.0%} of rounds",
                  flush=True)  # fmt: skip
            del x, ws
            torch.cuda.empty_cache()
    out = {
        "label": "DIAGNOSTIC",
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(dev),
        "vit_m": vit_m,
        "llm_m": llm_m,
        "rounds": a.rounds,
        "iters": a.iters,
        "results": results,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
