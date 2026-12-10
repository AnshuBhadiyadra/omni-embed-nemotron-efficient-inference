"""CUDA-synced timing, warm-up/repeat logic, and summary statistics."""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass


def cuda_sync(device_ids: list[int] | None = None) -> None:
    try:
        import torch
    except ImportError:  # pragma: no cover
        return
    if not torch.cuda.is_available():
        return
    for i in device_ids if device_ids is not None else range(torch.cuda.device_count()):
        torch.cuda.synchronize(i)


def summarize(values: list[float]) -> dict:
    """Median + spread. `n` is always reported."""
    if not values:
        raise ValueError("no values to summarize")
    s = sorted(values)
    n = len(s)

    def q(p: float) -> float:
        if n == 1:
            return s[0]
        pos = p * (n - 1)
        lo = int(pos)
        hi = min(lo + 1, n - 1)
        return s[lo] + (s[hi] - s[lo]) * (pos - lo)

    return {
        "n": n,
        "median": statistics.median(s),
        "mean": statistics.fmean(s),
        "min": s[0],
        "max": s[-1],
        "p25": q(0.25),
        "p75": q(0.75),
        "stdev": statistics.stdev(s) if n > 1 else 0.0,
    }


@dataclass
class TimedRun:
    times_s: list[float]
    last_result: object
    first_call_s: float | None = None


def timed_repeats(
    fn: Callable[[], object],
    *,
    warmup: int,
    repeats: int,
    device_ids: list[int] | None = None,
    before_each: Callable[[], None] | None = None,
    after_each: Callable[[int, float], None] | None = None,
) -> TimedRun:
    """Run `fn` `warmup` times (discarded), then `repeats` times timed with CUDA sync around each.

    The first warm-up call time is returned as `first_call_s` (cold-start first batch).
    """
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    first = None
    for i in range(warmup):
        cuda_sync(device_ids)
        t0 = time.perf_counter()
        fn()
        cuda_sync(device_ids)
        if i == 0:
            first = time.perf_counter() - t0
    times: list[float] = []
    result = None
    for i in range(repeats):
        if before_each:
            before_each()
        cuda_sync(device_ids)
        t0 = time.perf_counter()
        result = fn()
        cuda_sync(device_ids)
        dt = time.perf_counter() - t0
        times.append(dt)
        if after_each:
            after_each(i, dt)
    return TimedRun(times, result, first)
