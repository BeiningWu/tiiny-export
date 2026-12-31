"""PlannedKernelOp wrapper for parameterized W4 dense MLP."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ....kernel_op import KernelPlan, PlannedKernelOp
from ....recipe import Kernel
from .plan import W4MlpProblem, W4MlpSchedule, build_w4_mlp_plan


_CSRC = Path(__file__).resolve().parent / "csrc"
_MOE_GENERIC_CSRC = Path(__file__).resolve().parents[2] / "moe" / "generic" / "csrc"


@dataclass(frozen=True)
class GenericW4MlpOp(PlannedKernelOp):
    """Dual-core W4 dense gated MLP (SwiGLU/GeGLU) with optional fused RMSNorm and residual."""

    problem: W4MlpProblem
    schedule: W4MlpSchedule = W4MlpSchedule()

    @property
    def name(self) -> str:
        return "generic_w4_mlp"

    def build_plan(self) -> KernelPlan:
        return build_w4_mlp_plan(self.problem, self.schedule)

    def build(self) -> Kernel:
        return self.from_file(
            _CSRC / "entry.cpp",
            lut=self.problem.lut[0],
            include_dirs=(_CSRC, _MOE_GENERIC_CSRC),
            check_rvv=True,
        )
