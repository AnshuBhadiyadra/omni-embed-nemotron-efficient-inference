"""Pruning index math: oracle is transformers' own vision_utils on the full grid."""

from __future__ import annotations

import math

import pytest
import torch
from transformers import Qwen2_5OmniVisionEncoderConfig
from transformers.vision_utils import (
    get_vision_cu_seqlens,
    get_vision_position_ids,
    get_vision_window_index,
)

from omni_embed_fastpath.fastpath.prune import (
    kept_token_mask,
    matched_keep,
    prune_llm_inputs,
    prune_patches,
    pruned_vision_kwargs,
    select_units,
)

CFG = Qwen2_5OmniVisionEncoderConfig()
SMS, WS, PS = CFG.spatial_merge_size, CFG.window_size, CFG.patch_size
GRIDS = [[3, 12, 20], [3, 18, 32]]


def _grid(g):
    return torch.tensor([g], dtype=torch.long)


def _kept_shape(g):
    return g[0], g[1] // SMS, g[2] // SMS


def _kw(g, kept):
    return pruned_vision_kwargs(_grid(g), kept, SMS, WS, PS)


@pytest.mark.parametrize("g", GRIDS)
def test_keep_all_matches_hf(g):
    grid = _grid(g)
    kept = torch.ones(_kept_shape(g), dtype=torch.bool)
    out = _kw(g, kept)
    assert set(out) == {"position_ids", "cu_seqlens", "window_index", "cu_window_seqlens"}
    wi, cuw = get_vision_window_index(grid, SMS, WS, PS)
    assert torch.equal(out["position_ids"], get_vision_position_ids(grid, SMS))
    assert torch.equal(out["cu_seqlens"], get_vision_cu_seqlens(grid))
    assert torch.equal(out["window_index"], wi)
    assert torch.equal(out["cu_window_seqlens"], cuw)


def _window_keys(g, kept, window_index):
    """(t, window_h, window_w) of each kept unit, in window_index order (kept-unit numbering)."""
    t, hu, wu = _kept_shape(g)
    wsz = WS // SMS // PS
    tt, hh, ww = torch.meshgrid(torch.arange(t), torch.arange(hu), torch.arange(wu), indexing="ij")
    keys = torch.stack([tt, hh // wsz, ww // wsz], dim=-1)[kept]  # [K, 3] in original kept order
    return keys[window_index]


def test_half_kept_invariants():
    g = [3, 12, 20]
    t, hu, wu = _kept_shape(g)
    torch.manual_seed(0)
    kept = select_units(torch.rand(t, hu, wu), 0.5, seed=1)
    k = int(kept.sum())
    out = _kw(g, kept)

    wi = out["window_index"]
    assert torch.equal(wi.sort().values, torch.arange(k))

    cuw = out["cu_window_seqlens"]
    assert cuw[0] == 0 and cuw[-1] == 4 * k
    assert bool((cuw[1:] > cuw[:-1]).all())
    # segments are exactly the runs of one (t, window) in window order
    keys = _window_keys(g, kept, wi)
    runs = []
    for key in keys.tolist():
        if runs and runs[-1][0] == key:
            runs[-1][1] += 1
        else:
            runs.append([key, 1])
    assert [4 * n for _, n in runs] == (cuw[1:] - cuw[:-1]).tolist()
    assert len({tuple(r[0]) for r in runs}) == len(runs)  # a window is one contiguous run

    per_t = kept.sum(dim=(1, 2)) * 4
    cu = out["cu_seqlens"]
    assert torch.equal(cu[1:] - cu[:-1], per_t[per_t > 0].to(torch.int32))
    assert cu[-1] == 4 * k

    full = get_vision_position_ids(_grid(g), SMS)
    patch_keep = kept.reshape(-1).repeat_interleave(SMS * SMS)
    assert torch.equal(out["position_ids"], full[patch_keep])


def test_empty_frame_segment_dropped():
    g = [3, 12, 20]
    kept = torch.ones(_kept_shape(g), dtype=torch.bool)
    kept[2] = False
    out = _kw(g, kept)
    for name in ("cu_seqlens", "cu_window_seqlens"):
        assert bool((out[name][1:] > out[name][:-1]).all()), name
    n = int(kept.sum())
    assert out["cu_seqlens"].tolist() == [0, 4 * 60, 8 * 60]
    assert out["cu_window_seqlens"][-1] == 4 * n


def test_single_temporal_patch_keeps_all():
    scores = torch.rand(1, 6, 10)
    assert bool(select_units(scores, 0.25).all())


def test_select_units_count_order_ties():
    t, hu, wu = 4, 6, 10
    n = hu * wu
    scores = torch.randperm(t * n, dtype=torch.float32).reshape(t, hu, wu)
    scores[0] = 1e6  # t = 0 scores must not matter
    scores[1, 0, 0] = float("inf")
    kept = select_units(scores, 0.5)
    total = max(n, round(0.5 * t * n))
    assert int(kept.sum()) == total
    assert bool(kept[0].all())
    assert bool(kept[1, 0, 0])
    rest = scores[1:]
    cut = rest[kept[1:]].min()
    assert bool((rest[~kept[1:]] < cut).all())  # highest scores were kept

    flat = torch.zeros(t, hu, wu)
    a, b = select_units(flat, 0.5, seed=0), select_units(flat, 0.5, seed=1)
    assert int(a.sum()) == int(b.sum()) == total
    assert not torch.equal(a, b)
    lowest_index = torch.zeros(t, hu, wu, dtype=torch.bool)
    lowest_index.reshape(-1)[:total] = True
    assert not torch.equal(a, lowest_index) and not torch.equal(b, lowest_index)
    assert torch.equal(a, select_units(flat, 0.5, seed=0))  # deterministic per seed


def test_select_units_nan_raises():
    scores = torch.rand(3, 4, 4)
    scores[1, 2, 2] = float("nan")
    with pytest.raises(ValueError):
        select_units(scores, 0.5)


def test_select_units_keep_floor_is_first_frame():
    scores = torch.rand(3, 4, 4)
    kept = select_units(scores, 0.01)
    assert torch.equal(kept, torch.cat([torch.ones(1, 4, 4), torch.zeros(2, 4, 4)]).bool())


def test_matched_keep_capped_video():
    assert matched_keep(768, 600) == 300 / 384
    assert matched_keep(10, 10) == 1.0
    assert matched_keep(7, 3) == math.ceil(3 / 2) / math.ceil(7 / 2)


def test_prune_llm_inputs():
    t_id, v = 5, 9
    ids = torch.tensor([[t_id, v, v, v, v, t_id]])
    mask = torch.ones_like(ids)
    pos = torch.arange(6).reshape(1, 1, 6).repeat(3, 1, 1) * torch.tensor([1, 10, 100]).reshape(
        3, 1, 1
    )
    kept = torch.tensor([True, False, True, False])
    ids2, mask2, pos2 = prune_llm_inputs(ids, mask, pos, v, kept)
    assert ids2.tolist() == [[t_id, v, v, t_id]]
    assert mask2.tolist() == [[1, 1, 1, 1]]
    assert pos2.shape == (3, 1, 4)
    assert torch.equal(pos2, pos[:, :, [0, 1, 3, 5]])
    with pytest.raises(ValueError):
        prune_llm_inputs(ids, mask, pos, v, kept[:3])


def test_prune_patches_and_token_mask():
    t, hu, wu, d = 2, 3, 4, 5
    kept = torch.rand(t, hu, wu) > 0.5
    px = torch.arange(t * hu * wu * 4 * d, dtype=torch.float32).reshape(-1, d)
    out = prune_patches(px, kept)
    assert out.shape == (4 * int(kept.sum()), d)
    idx = kept.reshape(-1).nonzero().squeeze(1)
    ref = torch.cat([px[4 * i : 4 * i + 4] for i in idx.tolist()])
    assert torch.equal(out, ref)
    assert torch.equal(kept_token_mask(kept), kept.reshape(-1))


def test_window_layout_roundtrip():
    g = [3, 12, 20]
    t, hu, wu = _kept_shape(g)
    torch.manual_seed(3)
    kept = select_units(torch.rand(t, hu, wu), 0.4, seed=2)
    k = int(kept.sum())
    x = torch.randn(k, 7)
    wi = _kw(g, kept)["window_index"]
    assert torch.equal(x[wi][torch.argsort(wi)], x)
    full = torch.ones(t, hu, wu, dtype=torch.bool)
    hf_wi, _ = get_vision_window_index(_grid(g), SMS, WS, PS)
    assert torch.equal(_kw(g, full)["window_index"], hf_wi)


def test_vision_kwargs_dtypes():
    g = [3, 12, 20]
    kept = torch.rand(_kept_shape(g)) > 0.5
    kept[0] = True
    out = _kw(g, kept)
    grid = _grid(g)
    assert out["cu_seqlens"].dtype == torch.int32
    assert out["cu_window_seqlens"].dtype == torch.int32
    for v in out.values():
        assert v.device == grid.device


def test_select_units_keeps_float64_precision():
    # scores differing only below float32 resolution must not tie (a float32 cast would make them tie)
    scores = torch.tensor([float("inf"), 1.0, 1.0 + 1e-12], dtype=torch.float64).reshape(3, 1, 1)
    for seed in range(20):
        kept = select_units(scores, 2 / 3, seed=seed)
        assert kept.reshape(-1).tolist() == [True, False, True]


def test_prune_patches_requires_four_rows_per_unit():
    kept = torch.ones(2, 1, 1, dtype=torch.bool)
    with pytest.raises(ValueError, match="4 rows"):
        prune_patches(torch.zeros(4, 3), kept)  # 2 rows per unit
