import pytest
import torch
import torch.nn.functional as F

from omni_embed_fastpath.fastpath import sage_attention as sa


def _tiny_text():
    from transformers.models.qwen2_5_omni import modeling_qwen2_5_omni as m
    from transformers.models.qwen2_5_omni.configuration_qwen2_5_omni import Qwen2_5OmniTextConfig

    cfg = Qwen2_5OmniTextConfig(
        vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, rope_scaling={"mrope_section": [1, 1, 2],
        "type": "default", "rope_type": "default"},
    )  # fmt: skip
    cfg._attn_implementation = "sdpa"
    model = m.Qwen2_5OmniThinkerTextModel(cfg).eval()
    for layer in model.layers:  # the embedding model is bidirectional (remote code sets this)
        layer.self_attn.is_causal = False
    return model


@pytest.fixture(autouse=True)
def _reset():
    yield
    sa.reset()


def test_patch_touches_only_text_attention():
    model = _tiny_text()
    base_cfg = model.config
    n = sa.patch_model(model, {"kernel": "reference", "min_seq_len": 1})
    assert n == 2
    for layer in model.layers:
        assert layer.self_attn.config._attn_implementation == sa.KEY
        assert layer.self_attn.config is not base_cfg
    # masks are still built for the base implementation
    assert base_cfg._attn_implementation == "sdpa"


def test_reference_kernel_matches_unpatched_model():
    torch.manual_seed(0)
    model = _tiny_text()
    ids = torch.randint(0, 64, (1, 9))
    with torch.no_grad():
        ref = model(input_ids=ids).last_hidden_state
        sa.patch_model(model, {"kernel": "reference", "min_seq_len": 1})
        got = model(input_ids=ids).last_hidden_state
    assert sa.STATS["sage"] == 2 and sa.STATS["fallback"] == 0
    assert torch.allclose(got, ref, atol=1e-5)


def test_short_and_masked_calls_fall_back():
    torch.manual_seed(0)
    model = _tiny_text()
    ids = torch.randint(0, 64, (2, 6))
    mask = torch.tensor([[1] * 6, [1] * 4 + [0] * 2])
    with torch.no_grad():
        ref = model(input_ids=ids, attention_mask=mask).last_hidden_state
        sa.patch_model(model, {"kernel": "reference", "min_seq_len": 1})
        got = model(input_ids=ids, attention_mask=mask).last_hidden_state  # padded: mask present
    assert sa.STATS == {"sage": 0, "fallback": 2}
    assert torch.allclose(got, ref, atol=1e-5)

    sa.reset_stats()
    sa._STATE["min_seq_len"] = 100
    with torch.no_grad():
        model(input_ids=ids[:1])  # unmasked but shorter than min_seq_len
    assert sa.STATS == {"sage": 0, "fallback": 2}


def test_kernel_called_with_hnd_layout_scale_and_causality():
    seen = {}

    def fake(q, k, v, tensor_layout, is_causal, sm_scale, **kw):
        seen.update(
            layout=tensor_layout, causal=is_causal, scale=sm_scale, kw=kw, q=q.shape, k=k.shape
        )
        return F.scaled_dot_product_attention(
            q, k, v, is_causal=is_causal, scale=sm_scale, enable_gqa=True
        )

    sa._STATE.update(base="sdpa", min_seq_len=1, kwargs={"qk_quant_gran": "per_warp"})
    sa._KERNEL = fake

    class Mod(torch.nn.Module):
        is_causal = False

    q, k = torch.randn(1, 4, 5, 8), torch.randn(1, 2, 5, 8)
    out, w = sa.sage_forward(Mod(), q, k, k.clone(), None, scaling=0.3)
    assert seen == {
        "layout": "HND", "causal": False, "scale": 0.3, "kw": {"qk_quant_gran": "per_warp"},
        "q": (1, 4, 5, 8), "k": (1, 2, 5, 8),
    }  # fmt: skip
    assert out.shape == (1, 5, 4, 8) and w is None  # [B, L, H, D] like the flash-attn interface


def test_unknown_kernel_rejected():
    with pytest.raises(ValueError):
        sa.patch_model(_tiny_text(), {"kernel": "nope"})


def test_fallback_sees_base_config():
    """flash_attention_forward reads module.config._attn_implementation (job 74441 crash)."""
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from transformers.modeling_utils import AttentionInterface

    seen = []

    def base(module, *a, **kw):
        seen.append(module.config._attn_implementation)
        return sdpa_attention_forward(module, *a, **kw)

    AttentionInterface.register("fastpath_test_base", base)
    model = _tiny_text()
    model.config._attn_implementation = "fastpath_test_base"
    sa.patch_model(model, {"kernel": "reference", "min_seq_len": 100})
    with torch.no_grad():
        model(input_ids=torch.randint(0, 64, (1, 5)))
    assert seen == ["fastpath_test_base", "fastpath_test_base"]
    assert all(layer.self_attn.config._attn_implementation == sa.KEY for layer in model.layers)
