"""Shared NVTX range names and the stage recorder used by pipelines and the benchmark harness."""

from __future__ import annotations

import contextlib
import time
from collections.abc import Iterator
from dataclasses import dataclass, field

# Shared NVTX range names. Do not add ad-hoc names.
DECODE = "decode"
PREPROCESS = "preprocess"
VIT = "vit"
AUDIO_ENC = "audio_enc"
LLM = "llm"
POOL = "pool"
TRANSFER = "transfer"
SEARCH = "search"
STAGE_NAMES = (DECODE, PREPROCESS, VIT, AUDIO_ENC, LLM, POOL, TRANSFER, SEARCH)


def _torch():
    try:
        import torch

        return torch
    except ImportError:  # pragma: no cover
        return None


@dataclass
class StageRecorder:
    """Emits NVTX ranges always; records CUDA-synced durations when `sync_timing` is on.

    Pipelines use `with self.stages.range("vit"): ...`. Only names in STAGE_NAMES are allowed.
    """

    sync_timing: bool = False
    records: list[tuple[str, float]] = field(default_factory=list)

    @contextlib.contextmanager
    def range(self, name: str) -> Iterator[None]:
        if name not in STAGE_NAMES:
            raise ValueError(f"unknown stage {name!r}; allowed: {STAGE_NAMES}")
        torch = _torch()
        cuda = torch is not None and torch.cuda.is_available()
        if cuda:
            torch.cuda.nvtx.range_push(name)
        if self.sync_timing:
            if cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
        try:
            yield
        finally:
            if self.sync_timing:
                if cuda:
                    torch.cuda.synchronize()
                self.records.append((name, time.perf_counter() - t0))
            if cuda:
                torch.cuda.nvtx.range_pop()

    def reset(self) -> None:
        self.records.clear()

    def totals(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for name, dt in self.records:
            out[name] = out.get(name, 0.0) + dt
        return out
