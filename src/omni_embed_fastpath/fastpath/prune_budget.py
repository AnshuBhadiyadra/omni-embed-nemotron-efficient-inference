"""Per-video pruning budgets in LLM video tokens.

`budget_tokens` opens each video once (container metadata), counts sampled frames at the input fps and at the
fps to match, and predicts each sampling's unit grid `(T, Hu, Wu)` with the same two resizes the pipeline
uses (`gpu_pre.first_resize_hw` depends on the frame count, so the spatial grid can differ between the two
fps). Tokens = `T * Hu * Wu`. `video_keeps` turns input/target tokens into a keep fraction per video:
at `length_alpha = 0`, `keep = tokens_tgt / tokens_in`, and `select_units`' `round(keep * T * Hu * Wu)` is then
exactly `tokens_tgt`. `select_units` always keeps the first temporal patch (`floor`).

A video torchcodec cannot open gives `None` (warning); the pipeline resolves it from the decoded batch.
"""

from __future__ import annotations

import logging
import math
from concurrent.futures import ThreadPoolExecutor

log = logging.getLogger("fastpath.prune")

_BISECT_ITERS = 200  # c is bracketed in [0, max(n_in ** alpha)]; 200 halvings reach float precision


def video_keeps(
    n_in: list[int],
    n_target: list[int],
    length_alpha: float = 0.0,
    floor: list[int] | None = None,
) -> list[float]:
    """Keep fraction per video; `n_in[i]` / `n_target[i]` are units (tokens, or temporal patches) at the input
    fps / match fps; `floor[i]` (default 1) is the least a video keeps (one temporal patch of units).

    `length_alpha = 0`: `n_target[i] / n_in[i]` (matched keep, capped at 1). `length_alpha > 0`:
    `keep_i = clip(c * n_in[i] ** -alpha, floor[i] / n_in[i], 1)`, with `c` found by bisection so that
    `sum(keep_i * n_in[i])` equals `sum(n_target)` (the sum is continuous and non-decreasing in `c`, so the
    result is exact up to float error). Longer videos get a smaller keep. If the target total is below
    `sum(floor)` the floors win; if it is above `sum(n_in)` everything is kept.
    """
    if len(n_in) != len(n_target):
        raise ValueError(f"n_in and n_target differ in length: {len(n_in)} vs {len(n_target)}")
    floor = [1] * len(n_in) if floor is None else list(floor)
    if len(floor) != len(n_in):
        raise ValueError(f"floor and n_in differ in length: {len(floor)} vs {len(n_in)}")
    if any(n < 1 for n in n_in):
        raise ValueError("n_in must be >= 1 for every video")
    if length_alpha < 0:
        raise ValueError("length_alpha must be >= 0")
    if length_alpha == 0:
        return [min(1.0, t / n) for t, n in zip(n_target, n_in, strict=True)]
    lo_keep = [min(1.0, f / n) for f, n in zip(floor, n_in, strict=True)]

    def keeps_at(c: float) -> list[float]:
        return [
            max(lk, min(1.0, c * n**-length_alpha)) for lk, n in zip(lo_keep, n_in, strict=True)
        ]

    def total(c: float) -> float:
        return sum(k * n for k, n in zip(keeps_at(c), n_in, strict=True))

    goal = float(sum(n_target))
    # total(lo) = sum(floor), total(hi) = sum(n_in)
    lo, hi = 0.0, max(n**length_alpha for n in n_in)
    if goal <= total(lo):
        return keeps_at(lo)
    if goal >= total(hi):
        return keeps_at(hi)
    for _ in range(_BISECT_ITERS):
        mid = (lo + hi) / 2
        if total(mid) < goal:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-15 * hi:
            break
    return keeps_at(hi)


def _probe(path: str, fps_list: tuple[float, ...]) -> tuple[list[int], int, int]:
    """Sampled frame count at each fps and the source (height, width), from ONE container open."""
    from omni_embed_fastpath.fastpath import gpu_pre

    try:
        vfps, total, h0, w0 = gpu_pre.video_meta(path)
        return [len(gpu_pre.indices_from_meta(path, vfps, total, f)) for f in fps_list], h0, w0
    except Exception as e:  # name the video: a bare decoder error does not
        raise RuntimeError(f"{path}: {e}") from e


def budget_frames(
    paths: list[str], fps_in: float, fps_target: float, workers: int = 16
) -> tuple[list[int], list[int]]:
    """Sampled frame counts per video at `fps_in` and at `fps_target` (`gpu_pre.sample_indices` logic, which
    applies qwen_omni_utils' 768-frame cap, so a long video can have the same count at both fps)."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        res = list(pool.map(lambda p: _probe(p, (fps_in, fps_target))[0], paths))
    return [r[0] for r in res], [r[1] for r in res]


def predict_grid(
    nframes: int, h0: int, w0: int, vopts: dict, tps: int = 2, patch: int = 14, merge: int = 2
) -> tuple[int, int, int]:
    """Unit grid `(T, Hu, Wu)` the pipeline builds for `nframes` frames of `h0 x w0` (`gpu_pre.text_inputs`)."""
    from omni_embed_fastpath.fastpath import gpu_pre

    h1, w1 = gpu_pre.first_resize_hw(nframes, h0, w0)
    h2, w2 = gpu_pre.second_resize_hw(h1, w1, vopts, factor=patch * merge)
    return math.ceil(nframes / tps), h2 // patch // merge, w2 // patch // merge


def budget_tokens(
    paths: list[str],
    fps_in: float,
    fps_target: float,
    vopts: dict,
    workers: int = 16,
    tps: int = 2,
    patch: int = 14,
    merge: int = 2,
) -> list[dict | None]:
    """Per video: `{grid_in, grid_tgt, tokens_in, tokens_tgt}` predicted from container metadata, or None
    (warning naming the video) when torchcodec cannot read it."""

    def one(path: str) -> dict | None:
        try:  # any failure (unreadable container, missing dimensions) -> resolve at forward time
            (f_in, f_tgt), h0, w0 = _probe(path, (fps_in, fps_target))
            g_in = predict_grid(f_in, h0, w0, vopts, tps, patch, merge)
            g_tgt = predict_grid(f_tgt, h0, w0, vopts, tps, patch, merge)
        except Exception as e:  # noqa: BLE001  the run must not die on one video
            log.warning("prune budget: %s: cannot predict, resolving at forward time: %s", path, e)
            return None
        return {
            "grid_in": g_in,
            "grid_tgt": g_tgt,
            "tokens_in": math.prod(g_in),
            "tokens_tgt": math.prod(g_tgt),
        }

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, paths))
