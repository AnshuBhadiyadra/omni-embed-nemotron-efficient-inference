"""Suite registry. A suite is a function (cfg, ctx) -> dict of metrics sections."""

from __future__ import annotations

from collections.abc import Callable

SUITES: dict[str, Callable] = {}


def suite(name: str):
    def deco(fn):
        SUITES[name] = fn
        return fn

    return deco


def get_suite(name: str) -> Callable:
    from benchmark.suites import single_gpu_baseline  # noqa: F401  (registers)

    try:
        return SUITES[name]
    except KeyError:
        raise KeyError(f"unknown suite {name!r}; available: {sorted(SUITES)}") from None
