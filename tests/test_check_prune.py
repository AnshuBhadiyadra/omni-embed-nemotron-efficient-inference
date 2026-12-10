"""scripts/check_prune.py check (e) on a tiny random Qwen2.5-Omni vision encoder (CPU, float32): the pruned ViT
on whole temporal patches, and the t = 0 units under a random unit mask, reproduce the full run."""

import pytest
import torch

pytest.importorskip("transformers")
from transformers import Qwen2_5OmniVisionEncoderConfig
from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import Qwen2_5OmniVisionEncoder

from scripts.check_prune import vit_mask_checks


@pytest.fixture(scope="module")
def enc():
    torch.manual_seed(0)
    cfg = Qwen2_5OmniVisionEncoderConfig(
        depth=4,
        hidden_size=64,
        embed_dim=64,
        num_heads=4,
        out_hidden_size=32,
        fullatt_block_indexes=[1, 3],
        intermediate_size=128,
    )
    return Qwen2_5OmniVisionEncoder(cfg).eval().float()


def _px(enc, grid):
    t, gh, gw = grid
    d = 3 * enc.config.temporal_patch_size * enc.patch_size**2
    return torch.randn(t * gh * gw, d, generator=torch.Generator().manual_seed(1)), torch.tensor(
        [grid]
    )


GATED = [
    "e vit whole-patch mask: block-0 inputs",
    "e vit whole-patch mask: attention per block",
    "e vit t=0 under 50% unit mask: block-0 inputs",
    "e vit t=0 under 50% unit mask: attention per block",
]
INFO = [
    "e vit whole-patch mask: end-to-end (info)",
    "e vit t=0 under 50% unit mask: end-to-end (info)",
]


def _by_name(res):
    return {name: (ok, msg) for name, ok, msg in res}


@pytest.mark.parametrize("grid", [[6, 12, 20], [5, 16, 16], [2, 8, 12], [18, 20, 12]])
def test_vit_mask_checks_pass_exactly_on_cpu(enc, grid):
    px, g = _px(enc, grid)
    res = _by_name(vit_mask_checks(enc, px, g, min_cos=0.999999))
    assert set(res) == set(GATED + INFO)
    assert all(res[n][0] for n in GATED), res
    t, hu, wu = grid[0], grid[1] // 2, grid[2] // 2
    k_whole = sum(i % 3 != 1 for i in range(t)) * hu * wu
    msg = res["e vit whole-patch mask: attention per block"][1]
    assert f"K={k_whole} of N={t * hu * wu}" in msg  # K < N: patch 1 is dropped
    assert f"blocks={enc.config.depth}" in msg
    assert "min=1.000000" in res["e vit t=0 under 50% unit mask: end-to-end (info)"][1]


def test_vit_mask_checks_fail_below_gate(enc):
    px, g = _px(enc, [4, 8, 12])
    res = _by_name(vit_mask_checks(enc, px, g, min_cos=1.5))  # unreachable gate -> all gated fail
    assert [res[n][0] for n in GATED] == [False] * 4
    assert all(res[n][0] for n in INFO)  # info lines never gate


def test_vit_mask_checks_detect_cross_patch_leak(enc, monkeypatch):
    """A broken geometry (one attention segment over all kept patches) must fail the whole-patch check."""
    from omni_embed_fastpath.fastpath import prune as pr

    real = pr.pruned_vision_kwargs

    def leaky(grid, kept, *args):
        geom = real(grid, kept, *args)
        geom["cu_seqlens"] = geom["cu_seqlens"][[0, -1]]
        return geom

    monkeypatch.setattr(pr, "pruned_vision_kwargs", leaky)
    px, g = _px(enc, [6, 12, 20])
    res = _by_name(vit_mask_checks(enc, px, g, min_cos=0.999999))
    assert res["e vit whole-patch mask: attention per block"][0] is False


def test_vit_mask_checks_detect_window_leak(enc, monkeypatch):
    """Merging the first two windows of t = 0 must fail the t = 0 attention check."""
    from omni_embed_fastpath.fastpath import prune as pr

    real = pr.pruned_vision_kwargs

    def leaky(grid, kept, *args):
        geom = real(grid, kept, *args)
        cuw = geom["cu_window_seqlens"]
        geom["cu_window_seqlens"] = torch.cat([cuw[:1], cuw[2:]])
        return geom

    monkeypatch.setattr(pr, "pruned_vision_kwargs", leaky)
    px, g = _px(enc, [6, 12, 20])
    res = _by_name(vit_mask_checks(enc, px, g, min_cos=0.999999))
    assert res["e vit t=0 under 50% unit mask: attention per block"][0] is False


def test_vit_mask_checks_detect_wrong_window_order(enc, monkeypatch):
    """A wrong `window_index` (pruned rows fed in a different order) must fail the block-0 input check."""
    from omni_embed_fastpath.fastpath import prune as pr

    real = pr.pruned_vision_kwargs

    def shuffled(grid, kept, *args):
        geom = real(grid, kept, *args)
        geom["window_index"] = geom["window_index"].flip(0)
        return geom

    monkeypatch.setattr(pr, "pruned_vision_kwargs", shuffled)
    px, g = _px(enc, [6, 12, 20])
    res = _by_name(vit_mask_checks(enc, px, g, min_cos=0.999999))
    assert res["e vit t=0 under 50% unit mask: block-0 inputs"][0] is False


def test_vit_mask_checks_immune_to_row_count_noise(enc):
    """Noise that depends on the number of rows (as cuBLAS kernel choice does) shows in the end-to-end info
    line but must not fail the gated per-block checks: they never run the MLP on pruned rows."""
    px, g = _px(enc, [6, 12, 20])
    n_full = px.shape[0]

    def noisy(mod, args, out):
        if out.shape[0] != n_full:
            return out + 1e-2 * torch.randn_like(out)
        return out

    hooks = [b.mlp.register_forward_hook(noisy) for b in enc.blocks]
    try:
        res = _by_name(vit_mask_checks(enc, px, g, min_cos=0.999999))
    finally:
        for h in hooks:
            h.remove()
    assert all(res[n][0] for n in GATED), res
    assert "min=1.000000" not in res["e vit t=0 under 50% unit mask: end-to-end (info)"][1]


def test_vit_mask_checks_skip_single_patch(enc):
    px, g = _px(enc, [1, 8, 12])
    ((_name, ok, msg),) = vit_mask_checks(enc, px, g)
    assert ok and "SKIPPED" in msg


def test_parse_checks_subsets_and_rejects_unknown():
    import argparse

    from scripts.check_prune import CHECKS, parse_checks

    assert parse_checks("a,b,c,d") == frozenset("abcd")
    assert parse_checks("e") == frozenset("e")
    assert parse_checks(" e , a ") == frozenset("ae")
    assert parse_checks(",".join(CHECKS)) == frozenset("abcde")
    for bad in ("f", "a,x", "", ","):
        with pytest.raises(argparse.ArgumentTypeError):
            parse_checks(bad)
