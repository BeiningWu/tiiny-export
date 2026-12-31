"""PlannedKernelOp wrapper for dual-core fused W4 whole attention."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ....kernel_op import KernelPlan, PlannedKernelOp
from ....recipe import Kernel
from ..profile import exponent_table
from .plan import FusedW4AttnProblem, FusedW4AttnSchedule, build_fused_w4_attn_plan


_CSRC = Path(__file__).resolve().parent / "csrc"
_MOE_GENERIC_CSRC = Path(__file__).resolve().parents[2] / "moe" / "generic" / "csrc"
_FFN_W4_CSRC = Path(__file__).resolve().parents[2] / "ffn" / "w4" / "csrc"
_QKV_W4_CSRC = Path(__file__).resolve().parents[2] / "qkv" / "w4" / "csrc"


@dataclass(frozen=True)
class FusedW4AttentionOp(PlannedKernelOp):
    """Dual-core head-sharded fused W4 whole attention with optional post-norm and router."""

    problem: FusedW4AttnProblem
    schedule: FusedW4AttnSchedule = FusedW4AttnSchedule()

    @property
    def name(self) -> str:
        return "fused_w4_attention"

    def build_plan(self) -> KernelPlan:
        return build_fused_w4_attn_plan(self.problem, self.schedule)

    def build(self) -> Kernel:
        return self.from_file(
            _CSRC / "entry.cpp",
            lut=exponent_table(),
            include_dirs=(_CSRC, _MOE_GENERIC_CSRC, _FFN_W4_CSRC, _QKV_W4_CSRC),
            check_rvv=True,
        )
