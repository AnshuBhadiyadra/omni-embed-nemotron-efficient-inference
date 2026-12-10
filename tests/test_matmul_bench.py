import pytest

from scripts.matmul_bench import Shape, gemm_shapes, medians_from_diag

CFG = {
    "thinker_config": {
        "vision_config": {"hidden_size": 8, "intermediate_size": 20},
        "text_config": {
            "hidden_size": 16,
            "intermediate_size": 40,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
        },
    }
}


def _by_name(shapes):
    return {s.name: s for s in shapes}


def test_gemm_shapes_real_dims():
    s = _by_name(gemm_shapes(CFG, vit_m=100, llm_m=30))
    assert (s["vit.q"].m, s["vit.q"].n, s["vit.q"].k) == (100, 8, 8)
    assert (s["vit.qkv_packed"].m, s["vit.qkv_packed"].n, s["vit.qkv_packed"].k) == (100, 24, 8)
    assert (s["vit.gate_up_packed"].m, s["vit.gate_up_packed"].n) == (100, 40)
    assert (s["vit.down"].m, s["vit.down"].n, s["vit.down"].k) == (100, 8, 20)
    assert (s["llm.k"].m, s["llm.k"].n, s["llm.k"].k) == (30, 8, 16)  # kv dim = 2 heads x 4
    assert (s["llm.gate_up_packed"].m, s["llm.gate_up_packed"].n, s["llm.gate_up_packed"].k) == (
        30,
        80,
        16,
    )
    assert (s["llm.down"].m, s["llm.down"].n, s["llm.down"].k) == (30, 16, 40)


def test_packed_equals_sum_of_separate_n():
    shapes = gemm_shapes(CFG, vit_m=100, llm_m=30)
    for prefix in ("vit", "llm"):
        sep = {s.name: s for s in shapes if s.name.startswith(prefix) and s.group == "separate"}
        packed = {s.name: s for s in shapes if s.name.startswith(prefix) and s.group == "packed"}
        qkv = packed[f"{prefix}.qkv_packed"]
        assert qkv.n == sum(sep[f"{prefix}.{x}"].n for x in "qkv")
        gu = packed[f"{prefix}.gate_up_packed"]
        assert gu.n == sep[f"{prefix}.gate"].n + sep[f"{prefix}.up"].n


def test_pad16_rows_only_when_needed():
    names = {s.name for s in gemm_shapes(CFG, vit_m=100, llm_m=30)}
    # vision intermediate 20 is not a multiple of 16 -> padded rows; llm 40 is not either
    assert "vit.down_pad16" in names and "vit.gate_up_packed_pad16" in names
    cfg = {"thinker_config": {**CFG["thinker_config"]}}
    cfg["thinker_config"]["vision_config"] = {"hidden_size": 16, "intermediate_size": 32}
    s = _by_name(gemm_shapes(cfg, vit_m=100, llm_m=30))
    assert "vit.down_pad16" not in s
    assert s["vit.down"].k == 32
    padded = _by_name(gemm_shapes(CFG, vit_m=100, llm_m=30))["vit.down_pad16"]
    assert padded == Shape("vit.down_pad16", 100, 8, 32, "pad16")


def test_medians_from_diag():
    diag = {
        "videos": [
            {"vit_patches": 10, "llm_tokens": 5},
            {"vit_patches": 30, "llm_tokens": 9},
            {"vit_patches": 20, "llm_tokens": 7},
        ]
    }
    assert medians_from_diag(diag) == (20, 7)


def test_summarize_rows_packed_gain_and_fp8_speedup():
    from scripts.matmul_bench import summarize_rows

    def row(name, group, mode, ms, error=None):
        return {"name": name, "group": group, "mode": mode, "ms": ms, "error": error}

    rows = [
        row("vit.q", "separate", "bf16", 1.0),
        row("vit.k", "separate", "bf16", 1.0),
        row("vit.v", "separate", "bf16", 1.0),
        row("vit.qkv_packed", "packed", "bf16", 2.4),
        row("vit.gate", "separate", "bf16", 2.0),
        row("vit.up", "separate", "bf16", 2.0),
        row("vit.gate_up_packed", "packed", "bf16", 4.0),
        row("vit.q", "separate", "fp8_rowwise_with_quant", 0.5),
        row("vit.k", "separate", "fp8_rowwise_with_quant", None, error="cutlass cannot initialize"),
    ]
    s = summarize_rows(rows)
    assert s["packed_gain"]["vit.qkv"]["bf16"] == pytest.approx(0.2)  # 1 - 2.4 / 3.0
    assert s["packed_gain"]["vit.gate_up"]["bf16"] == pytest.approx(0.0)
    assert s["fp8_speedup"]["vit.q"]["fp8_rowwise_with_quant"] == pytest.approx(2.0)
    assert "vit.k" not in s["fp8_speedup"]  # errored row = no data, not slow
    assert s["errors"] == [["vit.k", "fp8_rowwise_with_quant", "cutlass cannot initialize"]]
