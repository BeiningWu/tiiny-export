"""PlannedKernelOp wrapper for dual-core GQA sliding-window FlashAttention."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ....kernel_op import KernelPlan, PlannedKernelOp
from ....recipe import Kernel
from ..profile import exponent_table
from .plan import GqaSlidingProblem, GqaSlidingSchedule, build_gqa_sliding_plan


_CSRC = Path(__file__).resolve().parent / "csrc"


@dataclass(frozen=True)
class GqaSlidingAttentionOp(PlannedKernelOp):
    """Dual-core KV-head-sharded mask-aware GQA FlashAttention (D=256)."""

    problem: GqaSlidingProblem
    schedule: GqaSlidingSchedule = GqaSlidingSchedule()

    @property
    def name(self) -> str:
        return "gqa_sliding_attention"

    def build_plan(self) -> KernelPlan:
        return build_gqa_sliding_plan(self.problem, self.schedule)

    def build(self) -> Kernel:
        return self.from_file(
            _CSRC / "entry.cpp",
            lut=exponent_table(),
            include_dirs=(_CSRC,),
            check_rvv=True,
        )
