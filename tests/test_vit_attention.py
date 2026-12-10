"""Grouped window attention must equal the per-window loop of transformers' Qwen2.5-Omni vision attention."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from omni_embed_fastpath.fastpath import vit_attention as va

HIDDEN, HEADS = 64, 4
HEAD_DIM = HIDDEN // HEADS


def _attention(attn_impl: str):
    from transformers.models.qwen2_5_omni.configuration_qwen2_5_omni import (
        Qwen2_5OmniVisionEncoderConfig,
    )
    from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import Qwen2_5OmniVisionAttention

    cfg = Qwen2_5OmniVisionEncoderConfig(hidden_size=HIDDEN, num_heads=HEADS, embed_dim=HIDDEN)
    cfg._attn_implementation = attn_impl
    torch.manual_seed(0)
    return Qwen2_5OmniVisionAttention(cfg).eval()


def _inputs(lengths: list[int], dtype=torch.float32):
    torch.manual_seed(1)
    seq = sum(lengths)
    hs = torch.randn(seq, HIDDEN, dtype=dtype)
    cos = torch.randn(seq, HEAD_DIM, dtype=dtype)
    sin = torch.randn(seq, HEAD_DIM, dtype=dtype)
    cu = torch.tensor([0] + lengths, dtype=torch.int32).cumsum(0)
    return hs, cu, (cos, sin)


@pytest.fixture(autouse=True)
def _restore_patch():
    va.unpatch()
    yield
    va.unpatch()


@pytest.mark.parametrize("attn_impl", ["sdpa", "eager"])
@pytest.mark.parametrize(
    "lengths",
    [
        [64, 32, 32, 16, 64, 16, 32],  # mixed window lengths, interleaved
        [64, 64, 64],  # all equal
        [200],  # a single full-attention chunk
        [4, 8],  # tiny
    ],
)
def test_grouped_matches_loop(attn_impl, lengths):
    attn = _attention(attn_impl)
    hs, cu, pe = _inputs(lengths)
    with torch.no_grad():
        ref = attn(hs, cu, position_embeddings=pe, max_seqlen=max(lengths))
        assert va.patch()
        assert va.is_patched()
        out = attn(hs, cu, position_embeddings=pe, max_seqlen=max(lengths))
    assert out.shape == ref.shape == (sum(lengths), HIDDEN)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)


def test_window_plan_covers_sequence_once():
    lengths = (64, 32, 32, 16, 64, 16)
    plan = va.window_plan(lengths)
    assert set(plan) == {64, 32, 16}
    assert plan[64].shape == (2, 64) and plan[32].shape == (2, 32) and plan[16].shape == (2, 16)
    seen = torch.cat([idx.flatten() for idx in plan.values()]).sort().values
    assert torch.equal(seen, torch.arange(sum(lengths)))


def test_patch_is_idempotent():
    assert va.patch() is True
    assert va.patch() is False
    va.unpatch()
    assert not va.is_patched()
