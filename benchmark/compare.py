"""Compare two result dirs: speedup, energy ratio, quality delta.

Usage: uv run python -m benchmark.compare results/<baseline_run> results/<variant_run>
Speedups are only valid if both runs used the same manifest hash and modality; otherwise warnings are emitted.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmark.harness.results import load_run


def _g(d: dict, *path, default=None):
    for p in path:
        if not isinstance(d, dict) or p not in d or d[p] is None:
            return default
        d = d[p]
    return d


def compare_runs(base: dict, var: dict) -> dict:
    warnings: list[str] = []
    bm, vm = _g(base, "workload", "manifest_hash"), _g(var, "workload", "manifest_hash")
    if bm != vm:
        warnings.append("manifest hash differs: results are NOT comparable")
    if _g(base, "workload", "modality") != _g(var, "workload", "modality"):
        warnings.append("modality differs: results are NOT comparable")
    for name, r in (("baseline", base), ("variant", var)):
        if _g(r, "flags", "plumbing_only"):
            warnings.append(f"{name} run is plumbing-only (not a result of record)")
        if _g(r, "flags", "gpu_shared_with_other_processes"):
            warnings.append(f"{name} run had other GPU processes present")
    be, ve = _g(base, "_env", "hostname"), _g(var, "_env", "hostname")
    if be != ve:
        warnings.append(f"different hosts ({be} vs {ve})")
    bn, vn = _g(base, "timing", "e2e_s", "n"), _g(var, "timing", "e2e_s", "n")

    def ratio(a, b):
        return None if a is None or b is None or b == 0 else a / b

    bt, vt = _g(base, "timing", "e2e_s", "median"), _g(var, "timing", "e2e_s", "median")
    be_j, ve_j = _g(base, "energy", "total_j"), _g(var, "energy", "total_j")
    bm_ = _g(base, "energy", "method")
    vm_ = _g(var, "energy", "method")
    if bm_ != vm_:
        warnings.append(f"energy methods differ ({bm_} vs {vm_})")
    bper = _g(base, "energy", "joules_per_video")
    vper = _g(var, "energy", "joules_per_video")
    q = _g(var, "quality", default={}) or {}
    bq = _g(base, "quality", "retrieval", default={}) or {}
    vq = _g(var, "quality", "retrieval", default={}) or {}
    if not q.get("cosine_vs_ref") and _g(var, "pipeline") != _g(base, "pipeline"):
        warnings.append("NO correctness-gate numbers for the variant: speedup is not a valid result")
    out = {
        "baseline": base["run_id"],
        "variant": var["run_id"],
        "n_repeats": {"baseline": bn, "variant": vn},
        "speedup_e2e": ratio(bt, vt),
        "videos_per_sec": {"baseline": _g(base, "throughput", "videos_per_sec"), "variant": _g(var, "throughput", "videos_per_sec")},
        "tokens_per_sec": {"baseline": _g(base, "throughput", "tokens_per_sec"), "variant": _g(var, "throughput", "tokens_per_sec")},
        "energy_ratio_variant_over_baseline": ratio(vper, bper),
        "total_energy_j": {"baseline": be_j, "variant": ve_j},
        "cosine_vs_ref": q.get("cosine_vs_ref"),
        "quality_delta": {k: (vq[k] - bq[k]) for k in vq if k in bq and isinstance(vq[k], (int, float)) and k.startswith(("recall", "ndcg"))},
        "warnings": warnings,
    }
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="benchmark.compare")
    p.add_argument("baseline", type=Path)
    p.add_argument("variant", type=Path)
    a = p.parse_args(argv)
    res = compare_runs(load_run(a.baseline), load_run(a.variant))
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
