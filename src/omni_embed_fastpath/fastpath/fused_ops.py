"""Fused elementwise ops for Qwen2.5-Omni (`fast.fused_ops: true`).

Why: the nsys profile of `fast_overlap` shows ~35 % of GPU kernel time in fp32
elementwise / copy / cat kernels around the GEMMs: RMSNorm (fp32 upcast, pow, mean, rsqrt, mul, downcast, weight mul
as separate kernels), the vision rotary embedding (two float casts, rotate_half cat, mul, add, downcast) and the
SwiGLU `silu(gate) * up`. Each is rewritten as a pure function and compiled with `torch.compile` (inductor fuses
each into one Triton kernel). The math is unchanged (fp32 internals, same casts at the boundaries), so outputs
agree up to floating-point reordering; the cosine gate against the baseline reference decides.

Patched (process-wide, idempotent, `unpatch()` restores):
- `Qwen2_5OmniRMSNorm.forward` (vision blocks, patch merger, LLM layers)
- `Qwen2_5OmniMLP.forward` (vision blocks) and `Qwen2MLP.forward` (LLM layers; the class local to the omni modeling file), silu activation only
- `modeling_qwen2_5_omni.apply_rotary_pos_emb_vision` (vision attention)

Shapes vary per video, so compilation uses torch's automatic dynamic shapes: the first videos trigger a few
compilations (warm-up pass absorbs them; cold-start cost is reported by the harness as `first_batch_pass_s`).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

_ORIG: dict[str, object] = {}
_COMPILED: dict[str, object] = {}


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Qwen2_5OmniRMSNorm.forward as a pure function."""
    x32 = x.to(torch.float32)
    variance = x32.pow(2).mean(-1, keepdim=True)
    x32 = x32 * torch.rsqrt(variance + eps)
    return weight * x32.to(x.dtype)


def swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """act_fn(gate) * up for silu."""
    return F.silu(gate) * up


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def rotary_vision(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """apply_rotary_pos_emb_vision as a pure function."""
    q32, k32 = q.float(), k.float()
    cos32, sin32 = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()
    q_embed = (q32 * cos32) + (_rotate_half(q32) * sin32)
    k_embed = (k32 * cos32) + (_rotate_half(k32) * sin32)
    return q_embed.to(q.dtype), k_embed.to(k.dtype)


def _compiled(name: str, fn):
    if name not in _COMPILED:
        _COMPILED[name] = torch.compile(fn)
    return _COMPILED[name]


def is_patched() -> bool:
    return bool(_ORIG)


def patch(exact_casts: bool = True) -> None:
    """Replace the unfused implementations with compiled fused ones (idempotent).

    exact_casts: inductor rounds to bf16 after every op like eager does (`emulate_precision_casts`); without it
    intermediates stay fp32 inside a fused kernel (slightly different, usually more accurate, rounding).
    """
    if _ORIG:
        return
    import torch._inductor.config as inductor_config

    inductor_config.emulate_precision_casts = bool(exact_casts)
    from transformers.models.qwen2_5_omni import modeling_qwen2_5_omni as m

    Qwen2MLP = m.Qwen2MLP

    rms_c = _compiled("rms", rms_norm)
    swiglu_c = _compiled("swiglu", swiglu)
    rope_c = _compiled("rope", rotary_vision)

    def norm_forward(self, hidden_states):
        return rms_c(hidden_states, self.weight, self.variance_epsilon)

    def make_mlp_forward(orig):
        def mlp_forward(self, x):
            if type(self.act_fn).__name__ not in ("SiLUActivation", "SiLU"):
                return orig(self, x)
            return self.down_proj(swiglu_c(self.gate_proj(x), self.up_proj(x)))

        return mlp_forward

    _ORIG["norm"] = m.Qwen2_5OmniRMSNorm.forward
    _ORIG["vmlp"] = m.Qwen2_5OmniMLP.forward
    _ORIG["lmlp"] = Qwen2MLP.forward
    _ORIG["rope"] = m.apply_rotary_pos_emb_vision
    m.Qwen2_5OmniRMSNorm.forward = norm_forward
    m.Qwen2_5OmniMLP.forward = make_mlp_forward(_ORIG["vmlp"])
    Qwen2MLP.forward = make_mlp_forward(_ORIG["lmlp"])
    m.apply_rotary_pos_emb_vision = rope_c


def unpatch() -> None:
    if not _ORIG:
        return
    from transformers.models.qwen2_5_omni import modeling_qwen2_5_omni as m

    Qwen2MLP = m.Qwen2MLP

    m.Qwen2_5OmniRMSNorm.forward = _ORIG["norm"]
    m.Qwen2_5OmniMLP.forward = _ORIG["vmlp"]
    Qwen2MLP.forward = _ORIG["lmlp"]
    m.apply_rotary_pos_emb_vision = _ORIG["rope"]
    _ORIG.clear()
