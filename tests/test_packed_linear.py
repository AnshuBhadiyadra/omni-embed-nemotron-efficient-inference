import pytest
import torch
from torch import nn

from omni_embed_fastpath.fastpath.packed_linear import pack_group, pack_model


class Attn(nn.Module):
    def __init__(self, h=8, kv=4, bias=True):
        super().__init__()
        self.q, self.k, self.v = nn.Linear(h, h, bias), nn.Linear(h, kv, bias), nn.Linear(h, kv, bias)

    def forward(self, x):
        return torch.cat([self.q(x), self.k(x), self.v(x)], dim=-1)


class Mlp(nn.Module):
    def __init__(self, h=8, i=12):
        super().__init__()
        self.gate_proj, self.up_proj = nn.Linear(h, i, False), nn.Linear(h, i, False)

    def forward(self, x):
        return self.gate_proj(x) * self.up_proj(x)


def test_packed_matches_separate():
    torch.manual_seed(0)
    a, x = Attn(), torch.randn(5, 3, 8)
    ref = a(x)
    pack_group(a, ("q", "k", "v"))
    assert torch.allclose(a(x), ref, atol=1e-6)
    assert a.q(x).shape == (5, 3, 8) and a.k(x).shape == (5, 3, 4)


def test_one_gemm_per_input_and_cache_released():
    torch.manual_seed(0)
    a, x = Attn(), torch.randn(4, 8)
    pack_group(a, ("q", "k", "v"))
    g = a.q.group
    calls = []
    orig = g.compute
    g.compute = lambda t: calls.append(1) or orig(t)
    a(x)
    assert len(calls) == 1
    assert g.x is None and g.y is None  # released after the last slice read it


def test_any_order_and_fresh_input():
    torch.manual_seed(0)
    a = Attn()
    x1, x2 = torch.randn(4, 8), torch.randn(4, 8)
    want_k2 = a.k(x2)
    want_v1 = a.v(x1)
    pack_group(a, ("q", "k", "v"))
    assert torch.allclose(a.v(x1), want_v1, atol=1e-6)  # starts a group on x1
    assert torch.allclose(a.k(x2), want_k2, atol=1e-6)  # new input: recomputed, not stale


def test_no_bias_group():
    torch.manual_seed(0)
    m, x = Mlp(), torch.randn(4, 8)
    ref = m(x)
    pack_group(m, ("gate_proj", "up_proj"))
    assert torch.allclose(m(x), ref, atol=1e-6)


def test_mixed_bias_rejected():
    a = Attn()
    a.k = nn.Linear(8, 4, bias=False)
    with pytest.raises(ValueError):
        pack_group(a, ("q", "k", "v"))


def test_pack_model_by_class_name():
    torch.manual_seed(0)
    root = nn.Sequential(Attn(), Mlp(), Attn())
    x = torch.randn(2, 8)
    ref = [root[0](x), root[1](x), root[2](x)]
    n = pack_model(root, {"Attn": ("q", "k", "v")})
    assert n == 2
    assert type(root[1].gate_proj) is nn.Linear  # Mlp not in the spec: untouched
    assert all(torch.allclose(m(x), r, atol=1e-6) for m, r in zip(root, ref, strict=True))


def _tiny_vision():
    from transformers.models.qwen2_5_omni import modeling_qwen2_5_omni as m
    from transformers.models.qwen2_5_omni.configuration_qwen2_5_omni import (
        Qwen2_5OmniVisionEncoderConfig,
    )

    cfg = Qwen2_5OmniVisionEncoderConfig(
        depth=2, hidden_size=32, intermediate_size=40, num_heads=2, out_hidden_size=16,
        patch_size=2, temporal_patch_size=2, spatial_merge_size=2, window_size=8,
        fullatt_block_indexes=[1], in_channels=3,
    )  # fmt: skip
    cfg._attn_implementation = "sdpa"
    return m.Qwen2_5OmniVisionEncoder(cfg).eval()


def _tiny_text():
    from transformers.models.qwen2_5_omni import modeling_qwen2_5_omni as m
    from transformers.models.qwen2_5_omni.configuration_qwen2_5_omni import Qwen2_5OmniTextConfig

    cfg = Qwen2_5OmniTextConfig(
        vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, rope_scaling={"mrope_section": [1, 1, 2],
        "type": "default", "rope_type": "default"},
    )  # fmt: skip
    cfg._attn_implementation = "sdpa"
    return m.Qwen2_5OmniThinkerTextModel(cfg).eval()


def test_real_qwen25_omni_vision_and_text():
    from omni_embed_fastpath.fastpath.packed_linear import QWEN25_OMNI_SPEC

    torch.manual_seed(0)
    vis = _tiny_vision()
    grid = torch.tensor([[2, 4, 4]])  # t, h, w in patches
    px = torch.randn(int(grid.prod()), 3 * 2 * 2 * 2)
    with torch.no_grad():
        ref = vis(px, grid_thw=grid)
        assert pack_model(vis, QWEN25_OMNI_SPEC) == 4  # 2 blocks x (attention + MLP)
        got = vis(px, grid_thw=grid)
    ref = getattr(ref, "last_hidden_state", ref)
    got = getattr(got, "last_hidden_state", got)
    assert torch.allclose(got, ref, atol=1e-5)

    txt = _tiny_text()
    ids = torch.randint(0, 64, (1, 7))
    with torch.no_grad():
        ref = txt(input_ids=ids).last_hidden_state
        assert pack_model(txt, QWEN25_OMNI_SPEC) == 2  # attention only; Qwen2MLP not in the spec
        got = txt(input_ids=ids).last_hidden_state
    assert torch.allclose(got, ref, atol=1e-5)
