"""Kernel time per shared NVTX stage, by kernel class, from an `nsys export --type sqlite` report. DIAGNOSTIC.

A kernel belongs to the innermost stage range (names in `omni_embed_fastpath.instrument.STAGE_NAMES`) that is open on
the thread that launched it, at the time of the launch (runtime API row with the kernel's correlationId).
Kernels launched outside any stage range go to `(none)`. Per stage it also reports launch/idle gaps: for each
range instance, span (first kernel start to last kernel end) minus busy (union of kernel intervals); the
instances are then summed, so time between instances (other stages, decode) is not counted as a gap.

Same join as nsys2json (github.com/chenyu-jiang/nsys2json) and nsys's own `nvtx_gpu_proj_sum` projection,
which the measurement job runs as a cross-check; neither splits time by kernel class.

Usage: python scripts/nsys_breakdown.py <report.sqlite> --out <json>
"""

from __future__ import annotations

import argparse
import bisect
import json
import re
import sqlite3
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from omni_embed_fastpath.instrument import STAGE_NAMES

NONE = "(none)"
NS = 1e-9


@dataclass(frozen=True)
class Range:
    name: str
    start: int
    end: int
    tid: int


@dataclass(frozen=True)
class Launch:
    corr: int
    start: int
    tid: int


@dataclass(frozen=True)
class Kernel:
    corr: int
    start: int
    end: int
    name: str


_CLASSES = (
    ("attention", re.compile(r"flash|fmha", re.IGNORECASE)),
    ("triton_fused", re.compile(r"^triton_", re.IGNORECASE)),
    ("gemm", re.compile(r"gemm|cutlass|xmma|cublas", re.IGNORECASE)),
    ("copy", re.compile(r"copy|cat", re.IGNORECASE)),
    ("reduce", re.compile(r"reduce", re.IGNORECASE)),
    ("elementwise", re.compile(r"elementwise", re.IGNORECASE)),
)


def classify(name: str) -> str:
    for cls, pat in _CLASSES:
        if pat.search(name):
            return cls
    return "other"


def assign(ranges, launches, kernels) -> list[tuple[Range | None, Kernel]]:
    """(innermost stage range or None, kernel) for every kernel, in input order."""
    by_tid: dict[int, list[Range]] = defaultdict(list)
    for r in ranges:
        if r.name in STAGE_NAMES:
            by_tid[r.tid].append(r)
    starts = {}
    for tid, rs in by_tid.items():
        rs.sort(key=lambda r: (r.start, -r.end))
        starts[tid] = [r.start for r in rs]
    launch = {lc.corr: lc for lc in launches}
    out = []
    for k in kernels:
        lc = launch.get(k.corr)
        found = None
        if lc is not None and lc.tid in by_tid:
            rs = by_tid[lc.tid]
            i = bisect.bisect_right(starts[lc.tid], lc.start) - 1
            while i >= 0:  # latest-starting range that still contains the launch = innermost
                if rs[i].end >= lc.start:
                    found = rs[i]
                    break
                i -= 1
        out.append((found, k))
    return out


def attribute(ranges, launches, kernels) -> dict[tuple[str, str], float]:
    out: dict[tuple[str, str], float] = defaultdict(float)
    for r, k in assign(ranges, launches, kernels):
        out[(r.name if r else NONE, classify(k.name))] += (k.end - k.start) * NS
    return dict(out)


def _union(ks: list[Kernel]) -> int:
    srt = sorted(ks, key=lambda k: k.start)
    busy, cur_s, cur_e = 0, srt[0].start, srt[0].end
    for k in srt[1:]:
        if k.start > cur_e:
            busy += cur_e - cur_s
            cur_s, cur_e = k.start, k.end
        else:
            cur_e = max(cur_e, k.end)
    return busy + cur_e - cur_s


def idle_gaps(instances: dict[str, list[list[Kernel]]]) -> dict[str, dict]:
    out = {}
    for stage, insts in instances.items():
        span = busy = 0
        for ks in insts:
            if not ks:
                continue
            span += max(k.end for k in ks) - min(k.start for k in ks)
            busy += _union(ks)
        out[stage] = {"span_s": span * NS, "busy_s": busy * NS, "gap_s": (span - busy) * NS}
    return out


_NEED = {
    "NVTX_EVENTS": ("start", "end", "text", "textId", "globalTid"),
    "StringIds": ("id", "value"),
    "CUPTI_ACTIVITY_KIND_RUNTIME": ("start", "correlationId", "globalTid"),
    "CUPTI_ACTIVITY_KIND_KERNEL": ("start", "end", "correlationId", "demangledName"),
}


def load_sqlite(path) -> tuple[list[Range], list[Launch], list[Kernel]]:
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        for table, cols in _NEED.items():
            have = [row[1] for row in con.execute(f"PRAGMA table_info({table})")]
            missing = [c for c in cols if c not in have]
            if missing:
                print(f"{table}: missing {missing}; actual columns: {have}", file=sys.stderr)
                sys.exit(2)
        ranges = [
            Range(name, s, e, tid)
            for s, e, name, tid in con.execute(
                "SELECT n.start, n.end, COALESCE(n.text, s.value), n.globalTid FROM NVTX_EVENTS n "
                "LEFT JOIN StringIds s ON n.textId = s.id WHERE n.end IS NOT NULL"
            )
            if name is not None
        ]
        launches = [
            Launch(c, s, tid)
            for s, c, tid in con.execute(
                "SELECT start, correlationId, globalTid FROM CUPTI_ACTIVITY_KIND_RUNTIME"
            )
        ]
        kernels = [
            Kernel(c, s, e, name)
            for s, e, c, name in con.execute(
                "SELECT k.start, k.end, k.correlationId, s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k "
                "JOIN StringIds s ON k.demangledName = s.id"
            )
        ]
    finally:
        con.close()
    return ranges, launches, kernels


def breakdown(ranges, launches, kernels, top: int = 15) -> dict:
    pairs = assign(ranges, launches, kernels)
    per_stage: dict[str, dict] = {}
    inst: dict[str, dict[Range, list[Kernel]]] = defaultdict(lambda: defaultdict(list))
    names: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for r, k in pairs:
        stage = r.name if r else NONE
        d = per_stage.setdefault(stage, {"total_s": 0.0, "by_class": defaultdict(float)})
        dt = (k.end - k.start) * NS
        d["total_s"] += dt
        d["by_class"][classify(k.name)] += dt
        names[stage][k.name] += dt
        if r is not None:
            inst[stage][r].append(k)
    gaps = idle_gaps({s: list(by_r.values()) for s, by_r in inst.items()})
    for stage, d in per_stage.items():
        d["by_class"] = dict(sorted(d["by_class"].items(), key=lambda kv: -kv[1]))
        d.update(gaps.get(stage, {"span_s": None, "busy_s": None, "gap_s": None}))
    top_kernels = {
        s: [[n, t] for n, t in sorted(v.items(), key=lambda kv: -kv[1])[:top]]
        for s, v in names.items()
    }
    return {"label": "DIAGNOSTIC", "per_stage": per_stage, "top_kernels": top_kernels}


def _print_table(res: dict) -> None:
    classes = ["gemm", "attention", "triton_fused", "elementwise", "copy", "reduce", "other"]
    print(
        f"{'stage':<12}{'total_s':>10}"
        + "".join(f"{c[:11]:>12}" for c in classes)
        + f"{'gap_s':>10}"
    )
    for stage, d in sorted(res["per_stage"].items(), key=lambda kv: -kv[1]["total_s"]):
        row = "".join(f"{d['by_class'].get(c, 0.0):>12.4f}" for c in classes)
        gap = d.get("gap_s")
        print(
            f"{stage:<12}{d['total_s']:>10.4f}{row}{(gap if gap is not None else float('nan')):>10.4f}"
        )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Kernel time per NVTX stage and kernel class (DIAGNOSTIC)"
    )
    ap.add_argument("sqlite", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--top", type=int, default=15)
    args = ap.parse_args(argv)
    res = breakdown(*load_sqlite(args.sqlite), top=args.top)
    res["source"] = str(args.sqlite)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1))
    _print_table(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
