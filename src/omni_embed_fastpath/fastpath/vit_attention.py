"""Grouped window attention for the Qwen2.5-Omni vision encoder (non-flash backends).

Why: in transformers v5.20.2 `Qwen2_5OmniVisionAttention.forward` runs ONE attention call per window
chunk in a Python list comprehension whenever the backend is not flash-attention
(`models/qwen2_5_omni/modeling_qwen2_5_omni.py`, the `else:` branch after `is_flash_attention_requested`).
With 112-px windows on a ~280x168 frame grid a video of ~225 frame pairs has ~1,350 windows per
windowed block, i.e. tens of thousands of tiny attention launches per video (28 of 32 blocks are windowed).

What: windows of equal length are gathered into one batch `[n_win, heads, L, head_dim]`, attended
with a single call of the same attention interface, and scattered back. Per-window math is unchanged,
so the result is exact up to floating-point reordering. Typical grids have 2-4 distinct window lengths,
so a windowed block makes 2-4 calls instead of ~1,350.

The flash-attention branch is untouched (it already makes one varlen call per block). `patch()` is
idempotent and `unpatch()` restores the original forward (used by the tests).
"""

from __future__ import annotations

import functools

import torch

_ORIG_FORWARD = None
_DEVICE_PLANS: dict[tuple, dict[int, torch.Tensor]] = {}
_MAX_DEVICE_PLANS = 64


@functools.lru_cache(maxsize=256)
def window_plan(lengths: tuple[int, ...]) -> dict[int, torch.Tensor]:
    """Map window length -> LongTensor [n_windows_of_that_length, length] of token positions (CPU).

    Windows are contiguous in the sequence: window i covers [sum(lengths[:i]), sum(lengths[:i+1])).
    """
    groups: dict[int, list[list[int]]] = {}
    start = 0
    for ln in lengths:
        ln = int(ln)
        if ln <= 0:
            raise ValueError(f"window length must be positive, got {ln}")
        groups.setdefault(ln, []).append(list(range(start, start + ln)))
        start += ln
    return {ln: torch.tensor(rows, dtype=torch.long) for ln, rows in groups.items()}


def _device_plan(lengths: tuple[int, ...], device: torch.device) -> dict[int, torch.Tensor]:
    key = (lengths, str(device))
    plan = _DEVICE_PLANS.get(key)
    if plan is None:
        if len(_DEVICE_PLANS) >= _MAX_DEVICE_PLANS:
            _DEVICE_PLANS.pop(next(iter(_DEVICE_PLANS)))
        plan = {ln: idx.to(device) for ln, idx in window_plan(lengths).items()}
        _DEVICE_PLANS[key] = plan
    return plan


def grouped_forward(
    self,
    hidden_states: torch.Tensor,
    cu_seqlens: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    max_seqlen: int | None = None,
    **kwargs,
) -> torch.Tensor:
    """Drop-in replacement for `Qwen2_5OmniVisionAttention.forward` (same signature, same output)."""
    from transformers.models.qwen2_5_omni import modeling_qwen2_5_omni as m

    if m.is_flash_attention_requested(self.config):
        return _ORIG_FORWARD(
            self,
            hidden_states,
            cu_seqlens,
            position_embeddings=position_embeddings,
            max_seqlen=max_seqlen,
            **kwargs,
        )

    seq_length = hidden_states.shape[0]
    query_states = self.q(hidden_states).reshape(seq_length, self.num_heads, -1)
    key_states = self.k(hidden_states).reshape(seq_length, self.num_heads, -1)
    value_states = self.v(hidden_states).reshape(seq_length, self.num_heads, -1)
    cos, sin = position_embeddings
    query_states, key_states = m.apply_rotary_pos_emb_vision(query_states, key_states, cos, sin)
    # [S, H, D] from here on.

    attention_interface = m.ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, m.eager_attention_forward
    )
    dropout = 0.0 if not self.training else self.attention_dropout
    lengths = tuple(
        (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
    )  # one host sync, as in the original
    plan = _device_plan(lengths, hidden_states.device)

    out = torch.empty_like(query_states)
    for idx in plan.values():  # idx: [n, L] token positions
        q = query_states[idx].transpose(1, 2)  # [n, L, H, D] -> [n, H, L, D]
        k = key_states[idx].transpose(1, 2)
        v = value_states[idx].transpose(1, 2)
        res = attention_interface(
            self,
            q,
            k,
            v,
            attention_mask=None,
            scaling=self.scaling,
            dropout=dropout,
            is_causal=False,
            **kwargs,
        )[0]  # [n, L, H, D]
        out[idx] = res.to(out.dtype)

    attn_output = out.reshape(seq_length, -1).contiguous()
    return self.proj(attn_output)


def patch() -> bool:
    """Install the grouped forward on `Qwen2_5OmniVisionAttention`. Returns True if newly installed."""
    global _ORIG_FORWARD
    from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import (
        Qwen2_5OmniVisionAttention as A,
    )

    if A.forward is grouped_forward:
        return False
    _ORIG_FORWARD = A.forward
    A.forward = grouped_forward
    return True


def unpatch() -> None:
    global _ORIG_FORWARD
    from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import (
        Qwen2_5OmniVisionAttention as A,
    )

    if _ORIG_FORWARD is not None and A.forward is grouped_forward:
        A.forward = _ORIG_FORWARD
    _ORIG_FORWARD = None


def is_patched() -> bool:
    from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import (
        Qwen2_5OmniVisionAttention as A,
    )

    return A.forward is grouped_forward
