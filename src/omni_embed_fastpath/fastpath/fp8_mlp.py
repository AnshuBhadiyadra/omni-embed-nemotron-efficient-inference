"""FP8 (e4m3, tensorwise) on the MLP up-projections, quantization fused into the preceding RMSNorm
(`fast.fp8_mlp`, LOSSY, Track B).

Scope: only the gate/up projections of the LLM MLP (Qwen2MLP, after
`post_attention_layernorm`) and the vision MLP (Qwen2_5OmniMLP, after `norm2`). Gate 1
(`results/_diag/73658-matmul_tensorwise.json`): tensorwise `torch._scaled_mm` is 1.70-1.90x bf16 on these GEMMs
without the activation quantization and 1.34-1.43x with an eager one; rowwise is 0.14-0.57x on this torch build.
down_proj stays bf16 (eager quantization made it 0.71x).

Mechanism: in each target layer the norm module is replaced by `Identity` and the MLP by `FP8MLP`, which owns
the original norm and MLP. For a large input it runs one compiled kernel group "RMSNorm -> scale -> e4m3"
(no bf16 normed tensor is written), then `_scaled_mm` for gate/up with pre-quantized weights (one scale per
weight tensor), then a compiled SwiGLU (+ bias for the vision MLP), then the original bf16 down_proj. Inputs
with fewer than `min_rows` tokens (text queries) take the original bf16 path, so the bf16 gate/up weights are
kept (LLM: +0.8 GB of fp8 weights on top).

Activation scale:
- dynamic: one amax over the whole normed input per call (a global reduction, so the norm and the quantization
  are two passes inside the compiled function);
- static: a per-layer amax from a calibration run (`scales`: {layer name: amax}), times `margin`; values beyond
  it saturate at +-448. One pass, as vLLM's `rms_norm_static_fp8_quant` pattern.

The residual is taken before the norm in both layer types, so removing the norm from the layer is safe.

pipeline_args.fast.fp8_mlp:
  targets: [llm, vit]
  scale: dynamic          # dynamic | static
  scales: null            # static: path to a JSON {layer name: amax} (scripts/fp8_check.py --calibrate)
  margin: 1.0             # static: scale = amax * margin / 448
  min_rows: 1024          # fewer tokens -> original bf16 path
  pack: {llm: false, vit: true}   # one _scaled_mm for gate+up (padded to a multiple of 16) or two
  fast_accum: false       # _scaled_mm use_fast_accum
  weight_scale: tensor    # tensor | channel (per-output-channel weight scales, applied in the SwiGLU kernel)
  smooth: null            # {alpha: 0.5, channels: <.npz {layer name: per-channel amax of the normed input}>}
                          # SmoothQuant scaling folded into the norm weight and the fp8 weights
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0
# target -> (layer class name, norm attribute)
TARGETS: dict[str, tuple[str, str]] = {
    "llm": ("Qwen2_5OmniDecoderLayer", "post_attention_layernorm"),
    "vit": ("Qwen2_5OmniVisionBlock", "norm2"),
}
STATS = {"fp8": 0, "fallback": 0}
_DEFAULTS = {
    "enabled": ("llm", "vit"),
    "min_rows": 1024,
    "gemm": "scaled_mm",  # scaled_mm | reference (dequantized fp32 matmul; CPU tests)
    "fast_accum": False,
    "record": False,  # calibration: keep the running per-layer amax in AMAX
    "record_channels": False,  # calibration: per-input-channel amax of the normed input in CH_AMAX
    "compile": True,
}
_STATE: dict = dict(_DEFAULTS)
AMAX: dict[str, torch.Tensor] = {}
CH_AMAX: dict[str, torch.Tensor] = {}
_FNS: dict[str, Callable] = {}


# ---- pure functions (compiled once each; torch's automatic dynamic shapes handle varying token counts)
def _normed(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    x32 = x.float()
    return w.float() * (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps))


def norm_quant_dynamic(x: torch.Tensor, w: torch.Tensor, eps: float):
    y = _normed(x, w, eps)
    s = y.abs().amax().clamp(min=1e-12) / FP8_MAX
    return (y / s).clamp(-FP8_MAX, FP8_MAX).to(FP8), s


def norm_quant_static(x: torch.Tensor, w: torch.Tensor, eps: float, inv_s: torch.Tensor):
    return (_normed(x, w, eps) * inv_s).clamp(-FP8_MAX, FP8_MAX).to(FP8)


def swiglu(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    return F.silu(g) * u


def swiglu_bias(g, u, bg, bu) -> torch.Tensor:
    return F.silu(g + bg) * (u + bu)


def swiglu_cs(g, u, cg, cu) -> torch.Tensor:
    """per-output-channel weight scales applied here (the GEMM ran with scale_b = 1)"""
    return (F.silu(g * cg) * (u * cu)).to(g.dtype)


def swiglu_cs_bias(g, u, cg, cu, bg, bu) -> torch.Tensor:
    return (F.silu(g * cg + bg) * (u * cu + bu)).to(g.dtype)


def _fn(name: str):
    if name not in _FNS:
        fn = globals()[name]
        _FNS[name] = torch.compile(fn, dynamic=True) if _STATE["compile"] else fn
    return _FNS[name]


def quantize_weight(w: torch.Tensor, per_channel: bool = False, pad_to: int = 16):
    """[N, K] -> ([K, N'] e4m3 column-major, GEMM scale_b, column scales or None); N padded with zero rows to a
    multiple of 16. Tensorwise: one scale, applied by `_scaled_mm`. Per channel: one scale per output row,
    applied in the SwiGLU kernel (`_scaled_mm` gets scale_b = 1)."""
    n = w.shape[0]
    pad = (-n) % pad_to
    if pad:
        w = torch.cat([w, w.new_zeros(pad, w.shape[1])])
    w = w.float()
    if per_channel:
        cs = w.abs().amax(1).clamp(min=1e-12) / FP8_MAX
        w8 = (w / cs[:, None]).clamp(-FP8_MAX, FP8_MAX).to(FP8)
        return w8.contiguous().t(), torch.ones((), device=w.device), cs
    s = w.abs().amax().clamp(min=1e-12) / FP8_MAX
    return (w / s).clamp(-FP8_MAX, FP8_MAX).to(FP8).contiguous().t(), s, None


def scaled_mm(q, s, w8t, sw, out_dtype) -> torch.Tensor:
    if _STATE["gemm"] == "reference":
        return ((q.float() * s) @ (w8t.float() * sw)).to(out_dtype)
    return torch._scaled_mm(
        q, w8t, scale_a=s, scale_b=sw, out_dtype=out_dtype, use_fast_accum=_STATE["fast_accum"]
    )


class FP8MLP(nn.Module):
    """norm + MLP of one layer; fp8 gate/up for large inputs, the original modules otherwise."""

    def __init__(
        self,
        name: str,
        target: str,
        norm: nn.Module,
        mlp: nn.Module,
        pack: bool,
        weight_scale: str = "tensor",
    ):
        super().__init__()
        if weight_scale not in ("tensor", "channel"):
            raise ValueError(
                f"fast.fp8_mlp.weight_scale must be tensor or channel, got {weight_scale!r}"
            )
        self.name, self.target, self.pack = name, target, pack
        self.per_channel = weight_scale == "channel"
        self.norm, self.mlp = norm, mlp
        g, u = mlp.gate_proj, mlp.up_proj
        if not (type(g) is nn.Linear and type(u) is nn.Linear):
            raise TypeError(
                f"{name}: gate/up are not plain nn.Linear (apply fp8_mlp before packing)"
            )
        self.inter = g.out_features
        self._w = (g.weight, u.weight)  # bf16 originals, kept for re-quantization (smooth/unsmooth)
        self.norm_w: torch.Tensor | None = None  # smoothed norm weight (fp32); None = norm.weight
        self._cols: torch.Tensor | None = None  # SmoothQuant factors folded into the weights
        self._quantize(None)
        self.has_bias = g.bias is not None
        self.bias = (g.bias, u.bias)  # kept here: packing may later replace the inner Linears
        self.inv_s: torch.Tensor | None = None  # static scale (1 / s) and s
        self.s: torch.Tensor | None = None

    @torch.no_grad()
    def _quantize(self, cols: torch.Tensor | None) -> None:
        self._cols = cols
        wg, wu = (w if cols is None else w.float() * cols for w in self._w)
        pc = self.per_channel
        self.w8 = (
            [quantize_weight(torch.cat([wg, wu]), pc)]
            if self.pack
            else [quantize_weight(wg, pc), quantize_weight(wu, pc)]
        )

    def set_weight_scale(self, mode: str) -> None:
        self.per_channel = mode == "channel"
        self._quantize(self._cols)

    @torch.no_grad()
    def smooth(self, ch_amax: torch.Tensor, alpha: float) -> torch.Tensor:
        """SmoothQuant (arXiv 2211.10438, eq. 4): s_j = max|X_j|^a / max|W_j|^(1-a); X/s is folded into the
        norm weight, W*s into the fp8 weights. Exact in real arithmetic; flattens activation channel outliers
        before the tensorwise quantization. Static scales must be calibrated after smoothing."""
        wg, wu = self._w
        wmax = torch.maximum(wg.abs().amax(0), wu.abs().amax(0)).float()
        ch = ch_amax.to(wmax.device, torch.float32)
        s = ch.clamp(min=1e-5).pow(alpha) / wmax.clamp(min=1e-5).pow(1.0 - alpha)
        self.norm_w = self.norm.weight.float() / s
        self._quantize(s)
        return s

    def unsmooth(self) -> None:
        self.norm_w = None
        self._quantize(None)

    def set_static(self, amax: float, margin: float) -> None:
        dev = self.w8[0][0].device
        s = max(float(amax) * float(margin), 1e-12) / FP8_MAX
        self.s = torch.tensor(s, dtype=torch.float32, device=dev)
        self.inv_s = torch.tensor(1.0 / s, dtype=torch.float32, device=dev)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lead = x.shape[:-1]
        x2 = x.reshape(-1, x.shape[-1])
        if self.target not in _STATE["enabled"] or x2.shape[0] < _STATE["min_rows"]:
            STATS["fallback"] += 1
            return self.mlp(self.norm(x))
        w = self.norm.weight if self.norm_w is None else self.norm_w
        eps = self.norm.variance_epsilon
        if _STATE["record_channels"]:
            ch = _normed(x2, w, eps).abs().amax(0)
            prev = CH_AMAX.get(self.name)
            CH_AMAX[self.name] = ch if prev is None else torch.maximum(prev, ch)
        if self.inv_s is not None:
            q, s = _fn("norm_quant_static")(x2, w, eps, self.inv_s), self.s
        else:
            q, s = _fn("norm_quant_dynamic")(x2, w, eps)
            if _STATE["record"]:
                prev = AMAX.get(self.name)
                a = s.detach() * FP8_MAX
                AMAX[self.name] = a if prev is None else torch.maximum(prev, a)
        n = self.inter
        if self.pack:
            w8t, sw, cs = self.w8[0]
            y = scaled_mm(q, s, w8t, sw, x.dtype)
            gate, up = y[:, :n], y[:, n : 2 * n]
            cg, cu = (None, None) if cs is None else (cs[:n], cs[n : 2 * n])
        else:
            (wg, sg, cg), (wu, su, cu) = self.w8
            gate = scaled_mm(q, s, wg, sg, x.dtype)[:, :n]
            up = scaled_mm(q, s, wu, su, x.dtype)[:, :n]
            cg, cu = (None, None) if cg is None else (cg[:n], cu[:n])
        if cg is not None:
            h = (
                _fn("swiglu_cs_bias")(gate, up, cg, cu, *self.bias)
                if self.has_bias
                else _fn("swiglu_cs")(gate, up, cg, cu)
            )
        elif self.has_bias:
            h = _fn("swiglu_bias")(gate, up, *self.bias)
        else:
            h = _fn("swiglu")(gate, up)
        STATS["fp8"] += 1
        return self.mlp.down_proj(h).reshape(*lead, -1)


def patch_model(model: nn.Module, cfg: dict | None = None) -> dict[str, int]:
    """Replace norm+MLP in every target layer; returns {target: layers patched}."""
    cfg = dict(cfg or {})
    targets = tuple(cfg.get("targets", ("llm", "vit")))
    bad = set(targets) - set(TARGETS)
    if bad:
        raise ValueError(f"fast.fp8_mlp.targets: unknown {sorted(bad)}; known {sorted(TARGETS)}")
    scale = cfg.get("scale", "dynamic")
    if scale not in ("dynamic", "static"):
        raise ValueError(f"fast.fp8_mlp.scale must be dynamic or static, got {scale!r}")
    amax = None
    if scale == "static":
        src = cfg.get("scales")
        if not src:
            raise ValueError("fast.fp8_mlp.scale: static needs `scales` (a JSON file or dict)")
        amax = src if isinstance(src, dict) else json.loads(Path(src).read_text())
        amax = amax.get("amax", amax)
    smooth = cfg.get("smooth")
    channels = None
    if smooth:
        src = smooth.get("channels")
        if not src:
            raise ValueError(
                "fast.fp8_mlp.smooth needs `channels` (an .npz file or dict of amax vectors)"
            )
        channels = dict(src) if isinstance(src, dict) else dict(np.load(src))
    pack = {"llm": False, "vit": True, **(cfg.get("pack") or {})}
    by_class = {TARGETS[t][0]: t for t in targets}
    counts = dict.fromkeys(targets, 0)
    for name, layer in list(model.named_modules()):
        t = by_class.get(type(layer).__name__)
        if t is None:
            continue
        norm_attr = TARGETS[t][1]
        f = FP8MLP(
            name,
            t,
            getattr(layer, norm_attr),
            layer.mlp,
            bool(pack[t]),
            cfg.get("weight_scale", "tensor"),
        )
        if channels is not None:
            if name not in channels:
                raise KeyError(f"fast.fp8_mlp.smooth.channels: no vector for {name}")
            f.smooth(torch.as_tensor(channels[name]), float(smooth.get("alpha", 0.5)))
        if amax is not None:
            if name not in amax:
                raise KeyError(f"fast.fp8_mlp.scales: no amax for {name}")
            f.set_static(amax[name], cfg.get("margin", 1.0))
        setattr(layer, norm_attr, nn.Identity())
        layer.mlp = f
        counts[t] += 1
    _STATE.update(
        enabled=targets,
        min_rows=int(cfg.get("min_rows", _DEFAULTS["min_rows"])),
        fast_accum=bool(cfg.get("fast_accum", False)),
        gemm=cfg.get("gemm", "scaled_mm"),
        compile=bool(cfg.get("compile", True)),
    )
    _FNS.clear()
    return counts


def amax_dict() -> dict[str, float]:
    return {k: float(v) for k, v in AMAX.items()}


def reset_stats() -> None:
    STATS.update(fp8=0, fallback=0)


def reset() -> None:
    _STATE.clear()
    _STATE.update(_DEFAULTS)
    _FNS.clear()
    AMAX.clear()
    CH_AMAX.clear()
    reset_stats()
