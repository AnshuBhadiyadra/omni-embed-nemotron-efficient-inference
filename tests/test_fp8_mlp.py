import pytest
import torch
import torch.nn.functional as F
from torch import nn

from omni_embed_fastpath.fastpath import fp8_mlp as fm

CPU = {"gemm": "reference", "compile": False, "min_rows": 1}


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
    for layer in model.layers:
        layer.self_attn.is_causal = False
    return model


def _cos(a, b):
    return F.cosine_similarity(a.flatten().float(), b.flatten().float(), dim=0).item()


@pytest.fixture(autouse=True)
def _reset():
    yield
    fm.reset()


def test_patch_replaces_llm_norm_and_mlp():
    model = _tiny_text()
    counts = fm.patch_model(model, {**CPU, "targets": ["llm"]})
    assert counts == {"llm": 2}
    for layer in model.layers:
        assert isinstance(layer.post_attention_layernorm, nn.Identity)
        assert isinstance(layer.mlp, fm.FP8MLP)
        assert layer.mlp.name.startswith("layers.")
        assert layer.mlp.w8[0][0].dtype == fm.FP8


def test_disabled_path_is_the_original_model():
    torch.manual_seed(0)
    model = _tiny_text()
    ids = torch.randint(0, 64, (1, 9))
    with torch.no_grad():
        ref = model(input_ids=ids).last_hidden_state
        fm.patch_model(model, {**CPU, "targets": ["llm"], "min_rows": 10**9})
        got = model(input_ids=ids).last_hidden_state
    assert fm.STATS == {"fp8": 0, "fallback": 2}
    assert torch.equal(got, ref)


def test_fp8_path_close_to_original():
    torch.manual_seed(0)
    model = _tiny_text()
    ids = torch.randint(0, 64, (1, 12))
    with torch.no_grad():
        ref = model(input_ids=ids).last_hidden_state
        fm.patch_model(model, {**CPU, "targets": ["llm"]})
        got = model(input_ids=ids).last_hidden_state
    assert fm.STATS == {"fp8": 2, "fallback": 0}
    assert not torch.equal(got, ref)
    assert _cos(got, ref) > 0.995


@pytest.mark.parametrize("weight_scale", ["tensor", "channel"])
@pytest.mark.parametrize("pack", [True, False])
def test_vision_mlp_with_bias_and_padding(pack, weight_scale):
    from transformers.models.qwen2_5_omni import modeling_qwen2_5_omni as m

    torch.manual_seed(0)
    cfg = type("C", (), {"hidden_size": 32, "intermediate_size": 40, "hidden_act": "silu"})()
    mlp = m.Qwen2_5OmniMLP(cfg, bias=True).eval()
    norm = m.Qwen2_5OmniRMSNorm(32, eps=1e-6)
    with torch.no_grad():
        norm.weight.uniform_(0.5, 1.5)
        x = torch.randn(50, 32)
        ref = mlp(norm(x))
        fm._STATE.update(CPU)
        f = fm.FP8MLP("blk", "vit", norm, mlp, pack=pack, weight_scale=weight_scale)
        assert all(
            w8t.shape[1] % 16 == 0 for w8t, _, _ in f.w8
        )  # 80 -> 80 packed, 40 -> 48 separate
        got = f(x)
    assert got.shape == ref.shape
    assert _cos(got, ref) > 0.995


def test_static_scale_from_calibration_matches_dynamic():
    torch.manual_seed(0)
    model = _tiny_text()
    ids = torch.randint(0, 64, (1, 12))
    with torch.no_grad():
        fm.patch_model(model, {**CPU, "targets": ["llm"]})
        fm._STATE["record"] = True
        dyn = model(input_ids=ids).last_hidden_state
        amax = fm.amax_dict()
        assert sorted(amax) == ["layers.0", "layers.1"]
        for layer in model.layers:
            layer.mlp.set_static(amax[layer.mlp.name], 1.0)
        fm._STATE["record"] = False
        sta = model(input_ids=ids).last_hidden_state
    assert torch.allclose(sta, dyn, atol=1e-4)


def test_static_needs_scales_for_every_layer():
    model = _tiny_text()
    with pytest.raises(ValueError, match="needs `scales`"):
        fm.patch_model(model, {**CPU, "targets": ["llm"], "scale": "static"})
    with pytest.raises(KeyError, match="layers.1"):
        fm.patch_model(
            _tiny_text(),
            {**CPU, "targets": ["llm"], "scale": "static", "scales": {"layers.0": 1.0}},
        )


def test_rejects_unknown_target_and_packed_input():
    with pytest.raises(ValueError, match="unknown"):
        fm.patch_model(_tiny_text(), {"targets": ["audio"]})
    from omni_embed_fastpath.fastpath import packed_linear

    model = _tiny_text()
    packed_linear.pack_model(model, {"Qwen2MLP": ("gate_proj", "up_proj")})
    with pytest.raises(TypeError, match="before packing"):
        fm.patch_model(model, {**CPU, "targets": ["llm"]})


def test_smoothing_is_exact_in_real_arithmetic_and_flattens_outliers():
    from transformers.models.qwen2_5_omni import modeling_qwen2_5_omni as m

    torch.manual_seed(0)
    cfg = type("C", (), {"hidden_size": 32, "intermediate_size": 48, "hidden_act": "silu"})()
    mlp = m.Qwen2MLP(cfg).eval()
    norm = m.Qwen2_5OmniRMSNorm(32, eps=1e-6)
    with torch.no_grad():
        norm.weight.fill_(1.0)
        norm.weight[3] = 40.0  # an outlier channel after the norm
        x = torch.randn(64, 32)
        ref = mlp(norm(x))
        fm._STATE.update(CPU)
        f = fm.FP8MLP("blk", "llm", norm, mlp, pack=False)
        plain = f(x)
        fm._STATE["record_channels"] = True
        f(x)
        fm._STATE["record_channels"] = False
        ch = fm.CH_AMAX["blk"]
        assert ch.shape == (32,) and ch.argmax().item() == 3
        s = f.smooth(ch, 0.5)
        # folded scales cancel: (x * w / s) @ (W * s)^T == (x * w) @ W^T
        y = fm._normed(x, f.norm_w, 1e-6) @ (f._w[0].float() * s).t()
        assert torch.allclose(y, fm._normed(x, norm.weight, 1e-6) @ f._w[0].float().t(), atol=1e-4)
        smoothed = f(x)
        f.unsmooth()
        assert torch.equal(f(x), plain)
    assert _cos(smoothed, ref) > _cos(plain, ref)


def test_smooth_config_needs_channels_for_every_layer():
    with pytest.raises(ValueError, match="channels"):
        fm.patch_model(_tiny_text(), {**CPU, "targets": ["llm"], "smooth": {"alpha": 0.5}})
    with pytest.raises(KeyError, match="layers.1"):
        fm.patch_model(
            _tiny_text(),
            {**CPU, "targets": ["llm"], "smooth": {"channels": {"layers.0": torch.ones(32)}}},
        )


def test_channel_weight_scales_keep_small_rows():
    torch.manual_seed(0)
    w = torch.randn(40, 32)
    w[:20] *= 1e-5  # rows far below the tensor amax fall into e4m3 subnormals under one scale

    def rel_err_small_rows(per_channel):
        w8t, sw, cs = fm.quantize_weight(w, per_channel)
        assert w8t.shape == (32, 48)  # 40 rows padded to 48
        deq = w8t.t().float() * sw * (1.0 if cs is None else cs[:, None])
        return ((deq[:20] - w[:20]).norm() / w[:20].norm()).item()

    assert rel_err_small_rows(True) < 0.05 and rel_err_small_rows(False) > 0.2


def test_set_weight_scale_requantizes():
    from transformers.models.qwen2_5_omni import modeling_qwen2_5_omni as m

    cfg = type("C", (), {"hidden_size": 32, "intermediate_size": 48, "hidden_act": "silu"})()
    mlp, norm = m.Qwen2MLP(cfg).eval(), m.Qwen2_5OmniRMSNorm(32, eps=1e-6)
    x = torch.randn(64, 32)
    with torch.no_grad():
        ref = mlp(norm(x))
        fm._STATE.update(CPU)
        f = fm.FP8MLP("blk", "llm", norm, mlp, pack=False)
        assert f.w8[0][2] is None
        f.set_weight_scale("channel")
        assert f.w8[0][2].shape == (48,)
        got = f(x)
    assert _cos(got, ref) > 0.995
