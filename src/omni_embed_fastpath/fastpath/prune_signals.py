"""Per-unit pruning signals for `prune.select_units`: higher score = more worth keeping.

One unit = one 2x2 spatial merge block of one temporal patch = 4 consecutive rows of `pixel_values` = one LLM
video token, in (t, hu, wu) row-major order. Every signal returns `[T, Hu, Wu]` with `inf` at t = 0 (the first
temporal patch has nothing to be redundant with, and `select_units` keeps it anyway).

- `pixel_scores`: mean abs difference of a unit's patch rows against the same unit at t-1 (pre-ViT, free).
- `mv_scores`: codec motion-vector energy from the `scripts/mv_probe.py` cache, rank-normalised; temporal
  patches with no usable vectors (keyframes) take the rank-normalised pixel score instead.
- `random_scores`: chance control.
- `embed_scores`: 1 - cosine(emb[t], emb[t-1]) on post-ViT unit embeddings (vLLM EVS, post-ViT so it saves
  LLM time only, not ViT time).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def _unit_grid(grid_thw: torch.Tensor, spatial_merge_size: int) -> tuple[int, int, int]:
    if tuple(grid_thw.shape) != (1, 3):
        raise ValueError(f"grid_thw must be [1, 3], got {tuple(grid_thw.shape)}")
    t, h, w = (int(v) for v in grid_thw[0].tolist())
    if h % spatial_merge_size or w % spatial_merge_size:
        raise ValueError(
            f"grid_thw {[t, h, w]} not divisible by spatial_merge_size {spatial_merge_size}"
        )
    return t, h // spatial_merge_size, w // spatial_merge_size


def pixel_scores(
    pixel_values: torch.Tensor, grid_thw: torch.Tensor, spatial_merge_size: int = 2
) -> torch.Tensor:
    """Mean abs difference of a unit's 4 patch rows vs the same unit at t-1; t = 0 -> inf."""
    t, hu, wu = _unit_grid(grid_thw, spatial_merge_size)
    n = t * hu * wu
    unit = spatial_merge_size**2
    if pixel_values.shape[0] != n * unit:
        raise ValueError(
            f"{pixel_values.shape[0]} rows, expected {n * unit} for grid {[t, hu, wu]}"
        )
    x = pixel_values.float().reshape(t, hu, wu, -1)
    diff = (x[1:] - x[:-1]).abs_().mean(dim=-1)  # in place: one [T-1, Hu, Wu, D] temporary
    out = torch.empty(t, hu, wu, dtype=torch.float32, device=pixel_values.device)
    out[0] = float("inf")
    out[1:] = diff
    return out


def random_scores(grid_thw: torch.Tensor, seed: int, spatial_merge_size: int = 2) -> torch.Tensor:
    """Seeded uniform scores (chance control); t = 0 -> inf."""
    t, hu, wu = _unit_grid(grid_thw, spatial_merge_size)
    gen = torch.Generator().manual_seed(seed)
    out = torch.rand(t, hu, wu, generator=gen)
    out[0] = float("inf")
    return out.to(grid_thw.device)


def _rank_normalise(x: torch.Tensor) -> torch.Tensor:
    """Average ranks (ties share one rank) over all finite entries, scaled to [0, 1]. `inf` and NaN stay."""
    out = x.clone().float()
    finite = torch.isfinite(out)
    vals = out[finite]
    if vals.numel() == 0:
        return out
    _, inverse, counts = torch.unique(vals, return_inverse=True, return_counts=True)
    upper = counts.cumsum(0).double()
    avg_rank = upper - (counts.double() - 1) / 2  # 1-based average rank of each distinct value
    r = avg_rank[inverse]
    n = vals.numel()
    out[finite] = ((r - 1) / (n - 1) if n > 1 else torch.zeros_like(r)).float()
    return out


def mv_scores(
    cache_dir: Path | str,
    video_id: str,
    grid_thw: torch.Tensor,
    pixel_fallback: torch.Tensor,
    spatial_merge_size: int = 2,
) -> torch.Tensor:
    """Rank-normalised motion-vector scores from `<cache_dir>/<video_id>.npz`; keyframe patches (NaN rows)
    take the rank-normalised `pixel_fallback` (a `pixel_scores` tensor). Both are ranked over all units of the
    whole video, average ranks for ties; `inf` stays `inf`."""
    path = Path(cache_dir) / f"{video_id}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"no motion-vector cache for video {video_id!r} at {path}")
    t, hu, wu = _unit_grid(grid_thw, spatial_merge_size)
    with np.load(path) as z:
        cached = torch.from_numpy(np.asarray(z["scores"], dtype=np.float32))
        kp = [int(i) for i in z["keyframe_patches"]]
    if cached.ndim != 3:
        raise ValueError(
            f"cache for video {video_id!r}: scores must be [T, Hu, Wu], got {tuple(cached.shape)}"
        )
    if cached.shape[0] != t:
        raise ValueError(
            f"video {video_id!r}: grid has T={t} but the motion-vector cache has T={cached.shape[0]}; "
            "the cache is computed at fps 2 only"
        )
    if tuple(cached.shape) != (t, hu, wu):
        raise ValueError(
            f"video {video_id!r}: grid shape {[t, hu, wu]} != cache shape {tuple(cached.shape)}"
        )
    if tuple(pixel_fallback.shape) != (t, hu, wu):
        raise ValueError(f"pixel_fallback {tuple(pixel_fallback.shape)} != grid {[t, hu, wu]}")
    mv = _rank_normalise(cached)
    px = _rank_normalise(pixel_fallback.detach().cpu().float())
    use_px = torch.isnan(mv)
    if kp:
        use_px[kp] = True
    out = torch.where(use_px, px, mv)
    return out.to(grid_thw.device)


def embed_scores(
    unit_emb: torch.Tensor, grid_thw: torch.Tensor, spatial_merge_size: int
) -> torch.Tensor:
    """EVS signal on post-ViT unit embeddings `[N, D]`: 1 - cos(emb[t], emb[t-1]) per unit, float32;
    t = 0 -> inf. Reference: vLLM `video_prune/evs.py` `compute_retention_mask`."""
    t, hu, wu = _unit_grid(grid_thw, spatial_merge_size)
    if unit_emb.shape[0] != t * hu * wu:
        raise ValueError(
            f"{unit_emb.shape[0]} embeddings, expected {t * hu * wu} for grid {[t, hu, wu]}"
        )
    e = unit_emb.float().reshape(t, hu, wu, -1)
    dis = 1 - torch.nn.functional.cosine_similarity(e[1:], e[:-1], dim=-1)
    out = torch.empty(t, hu, wu, dtype=torch.float32, device=unit_emb.device)
    out[0] = float("inf")
    out[1:] = dis
    return out
