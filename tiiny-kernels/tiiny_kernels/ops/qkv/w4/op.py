"""PlannedKernelOp wrapper for fused W4 QKV + Norm + RoPE."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ....kernel_op import KernelPlan, PlannedKernelOp
from ....recipe import Kernel
from .plan import W4QkvRopeProblem, W4QkvRopeSchedule, build_w4_qkv_rope_plan


_CSRC = Path(__file__).resolve().parent / "csrc"
_MOE_GENERIC_CSRC = Path(__file__).resolve().parents[2] / "moe" / "generic" / "csrc"
_FFN_W4_CSRC = Path(__file__).resolve().parents[2] / "ffn" / "w4" / "csrc"


@dataclass(frozen=True)
class GenericW4QkvRopeOp(PlannedKernelOp):
    """Dual-core head-sharded fused W4 QKV + input RMSNorm + QK/(V)Norm + RoPE."""

    problem: W4QkvRopeProblem
    schedule: W4QkvRopeSchedule = W4QkvRopeSchedule()

    @property
    def name(self) -> str:
        return "generic_w4_qkv_rope"

    def build_plan(self) -> KernelPlan:
        return build_w4_qkv_rope_plan(self.problem, self.schedule)

    def build(self) -> Kernel:
        return self.from_file(
            _CSRC / "entry.cpp",
            include_dirs=(_CSRC, _MOE_GENERIC_CSRC, _FFN_W4_CSRC),
            check_rvv=True,
        )
