"""SageAttention on the LLM's document attention (`fast.sage_attention`, LOSSY, Track B).

SageAttention2 (arXiv 2411.10958) quantises Q/K to INT8 and P/V to FP8 inside a flash-style kernel. The paper
reports 2.60x over FA2 on L40 (Table 9). Here it replaces only the LLM's (Qwen2_5OmniAttention) attention, and
only for long unmasked calls, i.e. the document forward (batch 1, no padding). Everything else (vision and
audio attention, padded query batches, short calls) keeps the base implementation (flash-attn-2 in the runs).

Mechanism: an attention function `fastpath_sage` is registered in transformers' `AttentionInterface`, and each LLM
attention module gets its own copy of the text config with `_attn_implementation = "fastpath_sage"` (the original
is kept as `_fastpath_base_config` and swapped back in for fallback calls, since flash-attn reads it). The text
model's own config is untouched, so masks are still built for the base implementation (none for an unpadded
batch under flash-attn-2, a 2D padding mask otherwise).

pipeline_args.fast.sage_attention:
  kernel: fp8_cuda        # fp8_cuda | fp16_cuda | fp16_triton | auto | reference (exact sdpa, plumbing check)
  min_seq_len: 1024       # shorter calls (queries) use the base implementation
  kwargs: {}              # passed to the kernel (qk_quant_gran, pv_accum_dtype, smooth_k, ...)

Needs the `sageattention` package (built from source for sm_89; see scripts/slurm/sage_check.sbatch). Calls are counted in `STATS`.
"""

from __future__ import annotations

import copy
from collections.abc import Callable

import torch
import torch.nn.functional as F

KEY = "fastpath_sage"
KERNELS = ("fp8_cuda", "fp16_cuda", "fp16_triton", "auto", "reference")
STATS = {"sage": 0, "fallback": 0}
_DEFAULTS = {"base": "sdpa", "kernel": "fp8_cuda", "min_seq_len": 1024, "kwargs": {}}
_STATE: dict = dict(_DEFAULTS)
_KERNEL: Callable | None = None


def _reference(q, k, v, tensor_layout="HND", is_causal=False, sm_scale=None, **kw):
    assert tensor_layout == "HND"
    return F.scaled_dot_product_attention(
        q, k, v, is_causal=is_causal, scale=sm_scale, enable_gqa=q.shape[1] != k.shape[1]
    )


def resolve_kernel(name: str) -> Callable:
    if name == "reference":
        return _reference
    import sageattention

    return {
        "fp8_cuda": lambda: sageattention.sageattn_qk_int8_pv_fp8_cuda,
        "fp16_cuda": lambda: sageattention.sageattn_qk_int8_pv_fp16_cuda,
        "fp16_triton": lambda: sageattention.sageattn_qk_int8_pv_fp16_triton,
        "auto": lambda: sageattention.sageattn,
    }[name]()


def _base(module) -> Callable:
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.qwen2_5_omni import modeling_qwen2_5_omni as m

    return ALL_ATTENTION_FUNCTIONS.get_interface(_STATE["base"], m.eager_attention_forward)


def call_base(module, *args, **kwargs):
    """Run the base attention function with the module's original config in place (flash-attn reads
    `module.config._attn_implementation` to pick its kernel)."""
    routed = module.config
    module.config = getattr(module, "_fastpath_base_config", routed)
    try:
        return _base(module)(module, *args, **kwargs)
    finally:
        module.config = routed


def sage_forward(
    module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float | None = None,
    dropout: float = 0.0,
    sliding_window: int | None = None,
    **kwargs,
):
    """transformers attention interface: q/k/v [B, H, L, D] in, ([B, L, H, D], None) out."""
    global _KERNEL
    if (
        attention_mask is not None
        or query.shape[2] < _STATE["min_seq_len"]
        or dropout > 0.0
        or sliding_window is not None
    ):
        STATS["fallback"] += 1
        return call_base(
            module,
            query,
            key,
            value,
            attention_mask,
            scaling=scaling,
            dropout=dropout,
            sliding_window=sliding_window,
            **kwargs,
        )
    if _KERNEL is None:
        _KERNEL = resolve_kernel(_STATE["kernel"])
    is_causal = bool(kwargs.get("is_causal", getattr(module, "is_causal", True)))
    out = _KERNEL(
        query,
        key,
        value,
        tensor_layout="HND",
        is_causal=is_causal,
        sm_scale=scaling,
        **_STATE["kwargs"],
    )
    STATS["sage"] += 1
    return out.transpose(1, 2), None


def patch_model(model: torch.nn.Module, cfg: dict | None = None) -> int:
    """Route every LLM attention module to `fastpath_sage`. Returns the number of modules routed."""
    from transformers.modeling_utils import AttentionInterface
    from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import Qwen2_5OmniAttention

    cfg = dict(cfg or {})
    kernel = cfg.get("kernel", _DEFAULTS["kernel"])
    if kernel not in KERNELS:
        raise ValueError(f"fast.sage_attention.kernel must be one of {KERNELS}, got {kernel!r}")
    AttentionInterface.register(KEY, sage_forward)
    copies: dict[int, object] = {}
    n = 0
    base = None
    for mod in model.modules():
        if not isinstance(mod, Qwen2_5OmniAttention):
            continue
        src = mod.config
        if id(src) not in copies:
            if base is None:
                base = src._attn_implementation
            new = copy.copy(src)
            new._attn_implementation = KEY
            copies[id(src)] = new
        mod._fastpath_base_config = src
        mod.config = copies[id(src)]
        n += 1
    _STATE.update(
        base=base or "sdpa",
        kernel=kernel,
        min_seq_len=int(cfg.get("min_seq_len", _DEFAULTS["min_seq_len"])),
        kwargs=dict(cfg.get("kwargs") or {}),
    )
    global _KERNEL
    _KERNEL = None
    return n


def reset_stats() -> None:
    STATS.update(sage=0, fallback=0)


def reset() -> None:
    global _KERNEL
    _STATE.clear()
    _STATE.update(_DEFAULTS, kwargs={})
    _KERNEL = None
    reset_stats()
