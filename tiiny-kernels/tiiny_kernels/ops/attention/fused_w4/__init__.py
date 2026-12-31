"""Fused dual-core W4 whole-attention operator (Norm + QKV + RoPE + KV Cache + GQA + O-proj + Residual)."""

from .op import FusedW4AttentionOp
from .plan import FusedW4AttnProblem, FusedW4AttnSchedule


__all__ = ["FusedW4AttentionOp", "FusedW4AttnProblem", "FusedW4AttnSchedule"]
