"""GPU preprocessing and fused ops: CPU-only equality tests on synthetic data (no model, no dataset)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from omni_embed_fastpath.fastpath import fused_ops, gpu_pre


def _baseline_pixels(frames_u8: torch.Tensor, vopts: dict) -> torch.Tensor:
    """qwen_omni_utils' resize + the HF video processor, on CPU: the path gpu_pixels replaces."""
    from torchvision import transforms
    from torchvision.transforms import InterpolationMode
    from transformers.models.qwen2_vl.video_processing_qwen2_vl import Qwen2VLVideoProcessor

    t, _, h0, w0 = frames_u8.shape
    h1, w1 = gpu_pre.first_resize_hw(t, h0, w0)
    video = transforms.functional.resize(
        frames_u8, [h1, w1], interpolation=InterpolationMode.BICUBIC, antialias=True
    ).float()
    vp = Qwen2VLVideoProcessor()
    out = vp(
        videos=[video],
        min_pixels=vopts["min_pixels"],
        max_pixels=vopts["max_pixels"],
        return_tensors="pt",
    )
    return out["pixel_values_videos"], out["video_grid_thw"], vp


def test_gpu_pixels_matches_hf_processor_on_cpu():
    g = torch.Generator().manual_seed(0)
    vopts = {"min_pixels": 6272, "max_pixels": 50176}
    for shape in [(8, 3, 360, 640), (6, 3, 480, 270)]:
        frames = torch.randint(0, 256, shape, generator=g, dtype=torch.uint8)
        ref, grid, vp = _baseline_pixels(frames, vopts)
        mine = gpu_pre.gpu_pixels(frames, vp, vopts)
        assert mine.shape == ref.shape
        t, h, w = (int(x) for x in grid[0])
        assert mine.shape[0] == t * h * w
        # <= one uint8 level (0.0145 in normalized units) anywhere; random noise is the worst case for resize kernels
        assert float((mine - ref).abs().max()) < 0.03
        assert float((mine - ref).abs().mean()) < 1e-3


def test_first_resize_is_multiple_of_28_and_deterministic():
    h1, w1 = gpu_pre.first_resize_hw(450, 360, 640)
    assert (h1 % 28, w1 % 28) == (0, 0)
    assert gpu_pre.first_resize_hw(450, 360, 640) == (h1, w1)


def test_second_resize_respects_pixel_bounds():
    h, w = gpu_pre.second_resize_hw(364, 644, {"min_pixels": 6272, "max_pixels": 50176})
    assert h % 28 == 0 and w % 28 == 0 and 6272 <= h * w <= 50176


def test_fused_functions_equal_reference_math():
    g = torch.Generator().manual_seed(1)
    x = torch.randn(37, 80, generator=g).bfloat16()
    w = torch.randn(80, generator=g).bfloat16()
    ref = w * (
        x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)
    ).to(x.dtype)
    assert torch.equal(fused_ops.rms_norm(x, w, 1e-6), ref)
    gate, up = torch.randn(5, 7, generator=g).bfloat16(), torch.randn(5, 7, generator=g).bfloat16()
    assert torch.equal(fused_ops.swiglu(gate, up), F.silu(gate) * up)

    from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import apply_rotary_pos_emb_vision

    q, k = torch.randn(11, 4, 16, generator=g).bfloat16(), torch.randn(11, 4, 16, generator=g).bfloat16()
    cos, sin = torch.randn(11, 16, generator=g), torch.randn(11, 16, generator=g)
    for a, b in zip(fused_ops.rotary_vision(q, k, cos, sin), apply_rotary_pos_emb_vision(q, k, cos, sin)):
        assert torch.equal(a, b)
