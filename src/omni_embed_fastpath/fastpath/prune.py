"""Pre-ViT video pruning: which units to keep, and the geometry the vision encoder needs for them.

One unit = one 2x2 spatial merge block of one temporal patch = one LLM video token = 4 consecutive ViT
patch rows. Rows of `pixel_values_videos` and LLM video tokens are both in (t, hu, wu) row-major unit order,
so one boolean `kept[T, Hu, Wu]` selects rows, tokens and geometry consistently.

transformers 5.x lets callers pass `position_ids`, `cu_seqlens`, `window_index` and `cu_window_seqlens` to the
Qwen2.5-Omni vision encoder instead of deriving them from `grid_thw` (`transformers/vision_utils.py`). The
encoder indexes `window_index` by unit, gathers `x[window_index]`, and un-permutes with
`argsort(window_index)`. Full-attention blocks use `cu_seqlens` (one segment per temporal patch), the other
blocks `cu_window_seqlens` (one segment per (t, window)).

`pruned_vision_kwargs` builds HF's full window order with HF's own function, filters it to the kept units,
renumbers them 0..K-1 in original order, and recounts segment lengths. With everything kept the output equals
HF's. Segments that become empty are dropped (`unique_consecutive`), because zero-length segments break
varlen attention kernels.

Scores for `select_units` come from a cheap per-unit signal (e.g. motion-vector energy, the EVS idea:
per-video percentile). Frame t = 0 is always kept (nothing precedes it to be redundant with).
"""

from __future__ import annotations

import math

import torch
from transformers.vision_utils import get_vision_position_ids, get_vision_window_index


def select_units(scores: torch.Tensor, keep: float, seed: int = 0) -> torch.Tensor:
    """Keep all of t = 0 and the highest-scoring units of t >= 1 so the total is
    `max(Hu*Wu, round(keep*T*Hu*Wu))`. Ties are broken by a seeded random order, never by index; `inf`
    beats any finite score. NaN scores raise `ValueError`.
    """
    if scores.ndim != 3:
        raise ValueError(f"scores must be [T, Hu, Wu], got {tuple(scores.shape)}")
    if bool(torch.isnan(scores).any()):
        raise ValueError("scores contain NaN")
    t, hu, wu = scores.shape
    per_frame = hu * wu
    kept = torch.zeros(t, hu, wu, dtype=torch.bool, device=scores.device)
    kept[0] = True
    n_rest = (t - 1) * per_frame
    n_extra = min(n_rest, max(per_frame, round(keep * t * per_frame)) - per_frame)
    if n_extra <= 0:
        return kept
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n_rest, generator=gen).to(scores.device)  # random order = tie-break
    rest = scores[1:].reshape(-1).double()[perm]  # float64: no float32 rounding into ties
    order = torch.sort(rest, descending=True, stable=True).indices[:n_extra]
    kept[1:].view(-1)[perm[order]] = True
    return kept


def matched_keep(n_frames_ref: int, n_frames_target: int, temporal_patch_size: int = 2) -> float:
    """Keep fraction whose temporal-patch count equals the target's, relative to the reference sampling."""
    tps = temporal_patch_size
    return math.ceil(n_frames_target / tps) / math.ceil(n_frames_ref / tps)


def pruned_vision_kwargs(
    grid_thw: torch.Tensor,
    kept: torch.Tensor,
    spatial_merge_size: int,
    window_size: int,
    patch_size: int,
) -> dict[str, torch.Tensor]:
    """Geometry kwargs for the vision encoder when only `kept` units are fed (see module docstring)."""
    if grid_thw.shape != (1, 3):
        raise ValueError(f"grid_thw must be [1, 3], got {tuple(grid_thw.shape)}")
    device = grid_thw.device
    t, gh, gw = (int(v) for v in grid_thw[0].tolist())
    sms = spatial_merge_size
    unit = sms * sms
    if tuple(kept.shape) != (t, gh // sms, gw // sms):
        raise ValueError(f"kept {tuple(kept.shape)} does not match grid_thw {[t, gh, gw]}")
    kept_flat = kept.reshape(-1).to(device=device, dtype=torch.bool)
    n_units = kept_flat.numel()

    full_wi, full_cuw = get_vision_window_index(grid_thw, sms, window_size, patch_size)
    full_wi = full_wi.to(device)
    full_cuw = full_cuw.to(device)

    # window_index: HF window order restricted to kept units, renumbered 0..K-1 in original order
    kept_in_order = kept_flat[full_wi]
    new_id = kept_flat.long().cumsum(0) - 1
    window_index = new_id[full_wi[kept_in_order]]

    # cu_window_seqlens: segment of each unit (in HF window order), recounted over kept units only
    seg_starts = full_cuw[:-1].long() // unit
    seg_of_pos = (
        torch.searchsorted(seg_starts, torch.arange(n_units, device=device), right=True) - 1
    )
    counts = torch.bincount(seg_of_pos[kept_in_order], minlength=seg_starts.numel())
    cu_window = torch.nn.functional.pad(counts.cumsum(0) * unit, (1, 0)).to(torch.int32)
    cu_window = torch.unique_consecutive(cu_window)

    # cu_seqlens: one segment per temporal patch, in patches
    per_t = kept.to(device).sum(dim=(1, 2)) * unit
    cu = torch.nn.functional.pad(per_t.cumsum(0), (1, 0)).to(torch.int32)
    cu = torch.unique_consecutive(cu)

    full_pos = get_vision_position_ids(grid_thw, sms)
    position_ids = full_pos[kept_flat.repeat_interleave(unit)]

    return {
        "position_ids": position_ids,
        "cu_seqlens": cu,
        "window_index": window_index,
        "cu_window_seqlens": cu_window,
    }


def prune_patches(
    pixel_values: torch.Tensor, kept: torch.Tensor, rows_per_unit: int = 4
) -> torch.Tensor:
    """Select the 4 patch rows of every kept unit: `[4N, D] -> [4K, D]`."""
    n = kept.numel()
    unit = rows_per_unit
    if n == 0 or pixel_values.shape[0] != n * unit:
        raise ValueError(f"{pixel_values.shape[0]} rows, expected {unit} rows per unit x {n} units")
    rows = pixel_values.reshape(n, unit, *pixel_values.shape[1:])
    return rows[kept.reshape(-1).to(pixel_values.device)].reshape(-1, *pixel_values.shape[1:])


def kept_token_mask(kept: torch.Tensor) -> torch.Tensor:
    """`[N]` mask over LLM video tokens (same (t, hu, wu) order as units)."""
    return kept.reshape(-1).to(torch.bool)


def prune_llm_inputs(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    position_ids: torch.Tensor,
    video_token_id: int,
    kept_tokens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Drop the video-token positions whose unit was pruned (single sequence).

    `input_ids`/`attention_mask`: `[L]` or `[1, L]`; `position_ids`: `[3, 1, L]` (mRoPE, left as computed
    for the full sequence: surviving tokens keep their original positions).
    """
    if input_ids.ndim == 2 and input_ids.shape[0] != 1:
        raise ValueError("prune_llm_inputs handles a single sequence")
    is_video = input_ids.reshape(-1) == video_token_id
    if int(is_video.sum()) != kept_tokens.numel():
        raise ValueError(f"{int(is_video.sum())} video tokens but {kept_tokens.numel()} kept flags")
    keep_pos = torch.ones_like(is_video)
    keep_pos[is_video] = kept_tokens.reshape(-1).to(device=is_video.device, dtype=torch.bool)
    return (
        input_ids[..., keep_pos],
        None if attention_mask is None else attention_mask[..., keep_pos],
        position_ids[..., keep_pos],
    )
