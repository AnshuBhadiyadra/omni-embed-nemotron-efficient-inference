"""Pruning signals: pixel, motion-vector (keyframe fallback), random and post-ViT embedding scores."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from omni_embed_fastpath.fastpath.prune import select_units
from omni_embed_fastpath.fastpath.prune_signals import (
    embed_scores,
    mv_scores,
    pixel_scores,
    random_scores,
)

D = 12  # row dim stand-in (real: 1176)


def _grid(t: int, hu: int, wu: int) -> torch.Tensor:
    return torch.tensor([[t, 2 * hu, 2 * wu]])


def _pixels(t: int, hu: int, wu: int, seed: int = 0) -> torch.Tensor:
    """[4N, D] rows in (t, hu, wu) unit order; frame t > 0 equals frame 0 unless the test edits it."""
    g = torch.Generator().manual_seed(seed)
    base = torch.randn(hu * wu * 4, D, generator=g)
    return base.repeat(t, 1)


def _write_cache(d: Path, vid: str, scores: np.ndarray, kp: list[int]) -> None:
    np.savez(
        d / f"{vid}.npz",
        scores=scores.astype(np.float32),
        keyframe_patches=np.asarray(kp, np.int64),
    )


# ---- pixel_scores
def test_pixel_scores_static_zero_and_inf_at_t0():
    s = pixel_scores(_pixels(3, 2, 2), _grid(3, 2, 2))
    assert s.shape == (3, 2, 2)
    assert torch.isinf(s[0]).all()
    assert (s[1:] == 0).all()


def test_pixel_scores_one_changed_unit_unique_max():
    px = _pixels(3, 2, 2)
    flat = 1 * 4 + 1 * 2 + 1  # unit (t=1, hu=1, wu=1)
    for t in (1, 2):  # the change persists, so only the t=0 -> t=1 step differs
        off = 4 * (t * 4 + 1 * 2 + 1)
        px[off : off + 4] += 1.0
    s = pixel_scores(px, _grid(3, 2, 2))
    finite = s[1:].reshape(-1)
    assert int(finite.argmax()) == (flat - 4)
    assert int((finite == finite.max()).sum()) == 1


def test_pixel_scores_bad_rows_raise():
    with pytest.raises(ValueError):
        pixel_scores(_pixels(3, 2, 2)[:-1], _grid(3, 2, 2))


# ---- random_scores
def test_random_scores_deterministic_per_seed():
    a = random_scores(_grid(3, 2, 2), seed=1)
    b = random_scores(_grid(3, 2, 2), seed=1)
    c = random_scores(_grid(3, 2, 2), seed=2)
    assert torch.equal(a, b)
    assert not torch.equal(a, c)
    assert a.shape == (3, 2, 2)
    assert torch.isinf(a[0]).all()
    assert torch.isfinite(a[1:]).all()


# ---- mv_scores
def test_mv_scores_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="vid_missing"):
        mv_scores(tmp_path, "vid_missing", _grid(3, 2, 2), torch.zeros(3, 2, 2))


def test_mv_scores_grid_shape_mismatch_raises(tmp_path):
    sc = np.zeros((3, 2, 2))
    sc[0] = np.inf
    _write_cache(tmp_path, "v", sc, [])
    with pytest.raises(ValueError, match="shape"):
        mv_scores(tmp_path, "v", _grid(3, 3, 2), torch.zeros(3, 3, 2))


def test_mv_scores_fps_mismatch_raises(tmp_path):
    sc = np.zeros((3, 2, 2))
    sc[0] = np.inf
    _write_cache(tmp_path, "v", sc, [])
    with pytest.raises(ValueError, match="fps"):
        mv_scores(tmp_path, "v", _grid(5, 2, 2), torch.zeros(5, 2, 2))


def test_mv_scores_keyframe_patch_uses_fallback(tmp_path):
    sc = np.zeros((3, 2, 2))
    sc[0] = np.inf
    sc[1] = np.arange(4).reshape(2, 2) + 1.0
    sc[2] = np.nan
    _write_cache(tmp_path, "v", sc, [2])
    fb = torch.zeros(3, 2, 2)
    fb[0] = float("inf")
    fb[1] = 5.0
    fb[2] = torch.tensor([[10.0, 20.0], [30.0, 40.0]])
    out = mv_scores(tmp_path, "v", _grid(3, 2, 2), fb)
    assert not torch.isnan(out).any()
    # fallback rank order is preserved inside the keyframe patch, values normalised to [0, 1]
    assert (out[2].reshape(-1).argsort() == torch.arange(4)).all()
    assert out[2].min() >= 0 and out[2].max() <= 1
    assert out[2, 1, 1] == 1.0  # largest pixel score of the video


def test_mv_scores_tied_zeros_equal_and_inf_survives(tmp_path):
    sc = np.zeros((3, 2, 2))
    sc[0] = np.inf
    sc[1, 0, 0] = 2.0  # everything else at t >= 1 is a tied zero
    _write_cache(tmp_path, "v", sc, [])
    out = mv_scores(tmp_path, "v", _grid(3, 2, 2), torch.zeros(3, 2, 2))
    assert torch.isinf(out[0]).all()
    tied = torch.cat([out[1].reshape(-1)[1:], out[2].reshape(-1)])
    assert (tied == tied[0]).all()  # no index-order leakage
    assert out[1, 0, 0] == 1.0
    assert tied[0] < 1.0
    assert torch.isfinite(out[1:]).all()


# ---- embed_scores
def test_embed_scores_static_zero():
    t, hu, wu = 3, 2, 3
    frame = torch.randn(hu * wu, 8)
    emb = frame.repeat(t, 1)
    s = embed_scores(emb, _grid(t, hu, wu), 2)
    assert s.shape == (t, hu, wu)
    assert torch.isinf(s[0]).all()
    assert torch.allclose(s[1:], torch.zeros(t - 1, hu, wu), atol=1e-6)


def test_embed_scores_bad_count_raises():
    with pytest.raises(ValueError):
        embed_scores(torch.randn(5, 8), _grid(3, 2, 2), 2)


def _vllm_compute_retention_mask(video_embeds, video_size_thw, spatial_merge_size, q):
    """Transcribed from vLLM abad4cc vllm/multimodal/video_prune/evs.py compute_retention_mask
    (with compute_retained_tokens_count inlined)."""
    T, H, W = map(int, video_size_thw)
    video_embeds = video_embeds.reshape(
        T, H // spatial_merge_size, W // spatial_merge_size, video_embeds.size(-1)
    )
    tokens_per_frame = (H // spatial_merge_size) * (W // spatial_merge_size)
    similarity = torch.nn.functional.cosine_similarity(
        video_embeds[1:, ...], video_embeds[:-1, ...], dim=-1
    )
    dissimilarity = 1 - similarity
    dissimilarity = torch.cat(
        [255 * torch.ones_like(video_embeds[:1, :, :, 0]), dissimilarity], dim=0
    )
    dissimilarity_flat = dissimilarity.view(-1)
    order = torch.argsort(dissimilarity_flat, dim=-1, descending=True, stable=True)
    total_tokens = tokens_per_frame * T
    retain_num_tokens = max(tokens_per_frame, int(total_tokens * (1 - q)))
    topk_indices = order[:retain_num_tokens]
    retention_mask = torch.zeros_like(dissimilarity_flat, dtype=torch.bool)
    retention_mask.index_fill_(0, topk_indices, True)
    return retention_mask.reshape(dissimilarity.size()).view(-1)


def test_embed_scores_matches_vllm_order():
    t, hu, wu = 4, 3, 2  # 24 units; keep 0.5 -> 12, an integer, so int() and round() agree
    keep = 0.5
    g = torch.Generator().manual_seed(0)
    emb = torch.randn(t * hu * wu, 16, generator=g)
    grid = _grid(t, hu, wu)
    ours = select_units(embed_scores(emb, grid, 2), keep).reshape(-1)
    ref = _vllm_compute_retention_mask(emb, grid[0], 2, q=1 - keep)
    assert int(ours.sum()) == int(ref.sum()) == 12
    assert torch.equal(ours, ref)
