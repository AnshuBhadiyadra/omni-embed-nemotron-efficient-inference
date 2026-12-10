"""Packed projections (`fast.packed_linear: true`): one GEMM for q/k/v (and gate/up) instead of two or three.

Each group of sibling `nn.Linear`s that read the same input (q, k, v; gate_proj, up_proj) is replaced by slice
modules that share one packed weight `[W_a; W_b; ...]`. The first slice called on an input runs the packed GEMM
once; every slice returns its own columns as a view (as HF's Qwen2.5-VL vision attention does with its packed
`qkv` Linear and `unbind`). The cached output is keyed on the input tensor's identity and dropped once every
slice has read it, so the model's forward code is unchanged and a slice called on a new input recomputes.

Exact up to floating-point reordering: cuBLAS may pick a different kernel for the wider N (cosine gate applies).
Gate 1 evidence: `results/_diag/73658-packed_ab.json` (ViT qkv +9.5 %, ViT gate_up +10.0 %, LLM qkv +6.0 %).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

# Qwen2.5-Omni thinker: vision attention, vision MLP, LLM attention. LLM gate/up measured no gain (-0.4 %).
QWEN25_OMNI_SPEC: dict[str, tuple[str, ...]] = {
    "Qwen2_5OmniVisionAttention": ("q", "k", "v"),
    "Qwen2_5OmniMLP": ("gate_proj", "up_proj"),
    "Qwen2_5OmniAttention": ("q_proj", "k_proj", "v_proj"),
}


class _Group:
    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None, widths: list[int]):
        self.weight, self.bias = weight, bias
        self.bounds = []
        lo = 0
        for w in widths:
            self.bounds.append((lo, lo + w))
            lo += w
        self.x: torch.Tensor | None = None
        self.y: torch.Tensor | None = None
        self.unread: set[int] = set()

    def compute(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)

    def read(self, i: int, x: torch.Tensor) -> torch.Tensor:
        if self.x is not x:  # holding a reference to x keeps its identity unique while cached
            self.x, self.y = x, self.compute(x)
            self.unread = set(range(len(self.bounds)))
        lo, hi = self.bounds[i]
        out = self.y[..., lo:hi]
        self.unread.discard(i)
        if not self.unread:
            self.x = self.y = None
        return out


class SliceLinear(nn.Module):
    def __init__(self, group: _Group, index: int, in_features: int, out_features: int):
        super().__init__()
        self.group, self.index = group, index
        self.in_features, self.out_features = in_features, out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.group.read(self.index, x)

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}, packed slice {self.index}"


@torch.no_grad()
def pack_group(parent: nn.Module, names: tuple[str, ...]) -> None:
    lins = [getattr(parent, n) for n in names]
    if not all(type(m) is nn.Linear for m in lins):
        raise TypeError(f"{type(parent).__name__}: {names} are not all plain nn.Linear")
    if len({m.bias is None for m in lins}) != 1:
        raise ValueError(f"{type(parent).__name__}: {names} mix bias and no bias")
    weight = torch.cat([m.weight for m in lins], dim=0).contiguous()
    bias = None if lins[0].bias is None else torch.cat([m.bias for m in lins]).contiguous()
    group = _Group(weight, bias, [m.out_features for m in lins])
    # keep the packed tensors in the module tree (state_dict, .to()) under the first slice's parent
    parent.register_buffer("_packed_" + "_".join(names) + "_weight", weight, persistent=False)
    if bias is not None:
        parent.register_buffer("_packed_" + "_".join(names) + "_bias", bias, persistent=False)
    for i, (n, m) in enumerate(zip(names, lins, strict=True)):
        setattr(parent, n, SliceLinear(group, i, m.in_features, m.out_features))


def pack_model(model: nn.Module, spec: dict[str, tuple[str, ...]] = QWEN25_OMNI_SPEC) -> int:
    """Pack every module whose class name is in `spec`; returns the number of groups packed."""
    n = 0
    for mod in list(model.modules()):
        names = spec.get(type(mod).__name__)
        if names and all(type(getattr(mod, x, None)) is nn.Linear for x in names):
            pack_group(mod, names)
            n += 1
    return n
