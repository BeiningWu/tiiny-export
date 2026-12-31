"""Operator classes for parameterized single-expert and dual-core routed W4 MoE."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ....kernel_op import KernelPlan, PlannedKernelOp
from ....recipe import Kernel
from .plan import MoEProblem, MoESchedule, build_expert_plan, build_routed_plan


_CSRC = Path(__file__).resolve().parent / "csrc"
_FFN_W4_CSRC = Path(__file__).resolve().parents[2] / "ffn" / "w4" / "csrc"


@dataclass(frozen=True)
class GenericExpertOp(PlannedKernelOp):
    """Single-core W4 SwiGLU/GeGLU expert projection for arbitrary (E, N, K) shapes."""

    problem: MoEProblem
    expert_id: int = 0
    schedule: MoESchedule = MoESchedule()

    @property
    def name(self) -> str:
        return "generic_expert"

    def build_plan(self) -> KernelPlan:
        return build_expert_plan(self.problem, self.expert_id, self.schedule)

    def build(self) -> Kernel:
        return self.from_file(
            _CSRC / "expert.cpp",
            include_dirs=(_CSRC,),
            lut=self.problem.lut[0],
            op_kind="moe",
            check_rvv=True,
        )


@dataclass(frozen=True)
class GenericMoEOp(PlannedKernelOp):
    """Dual-core routed W4 MoE operator for Qwen3-MoE, Gemma4 and similar architectures."""

    problem: MoEProblem
    schedule: MoESchedule = MoESchedule()

    @property
    def name(self) -> str:
        return "generic_moe"

    def build_plan(self) -> KernelPlan:
        return build_routed_plan(self.problem, self.schedule)

    def build(self) -> Kernel:
        return self.from_file(
            _CSRC / "routed.cpp",
            include_dirs=(_CSRC, _FFN_W4_CSRC),
            lut=self.problem.lut[0],
            op_kind="moe",
            check_rvv=True,
        )
