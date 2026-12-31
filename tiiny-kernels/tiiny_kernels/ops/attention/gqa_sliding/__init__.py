"""Mask-aware dual-core GQA sliding-window FlashAttention (D=256)."""

from .op import GqaSlidingAttentionOp
from .plan import GqaSlidingProblem, GqaSlidingSchedule


__all__ = ["GqaSlidingAttentionOp", "GqaSlidingProblem", "GqaSlidingSchedule"]
