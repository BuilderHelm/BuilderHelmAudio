"""Numerical rewrites suitable for the FP16 Cohere Transcribe 2.0 Core ML conversion."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import (
    CohereAsrV2EncoderFeedForward,
    CohereAsrV2RMSNorm,
)


class ScaledRMSNorm(nn.Module):
    """FP16-safe RMSNorm avoiding Core ML fp16 `pow` bugs and mean underflow on ANE.

    - Scales by max|x| so max(|normalized|) == 1.0, preventing FP16 overflow when
      encoder layers carry ~7,000 outlier channels.
    - Uses `normalized * normalized` (MIL `mul`) instead of `.square()` (`pow`),
      avoiding a Neural Engine fp16 `pow` bug on M2 Pro / macOS 15.6.
    - Reduces with `sum` (in [1.0, D]) and multiplies by sqrt(D) instead of `mean`
      (which drops near ~7.8e-4 when one massive outlier dominates 1,280 channels).
    """

    def __init__(self, source):
        super().__init__()
        self.weight = source.weight
        self.dim = source.weight.shape[0]
        self.sqrt_dim = math.sqrt(self.dim)
        self.root_eps_scaled = math.sqrt(self.dim * source.variance_epsilon) * 1000.0

    def forward(self, hidden):
        scale = hidden.abs().amax(dim=-1, keepdim=True).clamp(min=0.001)
        normalized = hidden / scale
        root_eps = (self.root_eps_scaled / scale) * 0.001
        sum_sq = (normalized * normalized).sum(dim=-1, keepdim=True) + (root_eps * root_eps)
        return (normalized * (torch.rsqrt(sum_sq) * self.sqrt_dim)) * self.weight


class ScaledFeedForward(nn.Module):
    """Keep SwiGLU products and down_proj accumulation safely inside FP16 range on ANE.

    In the 48-layer Cohere Transcribe 2.0 encoder, layer 45's SwiGLU product
    (silu(gate_proj(x)) * up_proj(x)) reaches ~26,645 on short English clips and
    overflows FP16 (65,504) during down_proj accumulation on Apple Neural Engine.
    Dividing by `scale` before the elementwise product and multiplying after the
    linear projection is algebraically exact in FP32 and eliminates ANE FP16 overflow.
    """

    def __init__(self, source, scale=32.0):
        super().__init__()
        self.gate_proj = source.gate_proj
        self.up_proj = source.up_proj
        self.down_proj = source.down_proj
        self.act_fn = source.act_fn
        self.inv_scale = 1.0 / scale
        self.scale = scale

    def forward(self, x):
        mid = (self.act_fn(self.gate_proj(x)) * self.inv_scale) * self.up_proj(x)
        out = F.linear(mid, self.down_proj.weight) * self.scale
        if self.down_proj.bias is not None:
            out = out + self.down_proj.bias
        return out


def prepare_fp16_norms(module):
    for name, child in module.named_children():
        if isinstance(child, CohereAsrV2RMSNorm):
            setattr(module, name, ScaledRMSNorm(child))
        else:
            prepare_fp16_norms(child)


def prepare_fp16_ffns(module, scale=32.0):
    for name, child in module.named_children():
        if isinstance(child, CohereAsrV2EncoderFeedForward):
            setattr(module, name, ScaledFeedForward(child, scale=scale))
        else:
            prepare_fp16_ffns(child, scale=scale)
