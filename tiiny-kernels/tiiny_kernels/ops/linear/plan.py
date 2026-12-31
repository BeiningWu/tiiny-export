"""Select a weighted Linear implementation before reading any weight data."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from ...kernel_op import KernelPlan, PlannedKernelOp
from ...recipe import Kernel
from ...weights import WeightSpec
from ...xh2.linear import LinearLayout
from .base import emit_base
from .projection import LinearOp, LinearProblem, LinearSchedule, Projection, _validate_linear_slots


@dataclass(frozen=True)
class LinearPlan(PlannedKernelOp):
    """A resolved weighted projection, shared by the expression DSL and structured callers."""

    op: Projection
    name: str = "linear"
    weight_name: str = "weight"
    input_index: int = 0
    residual_index: int | None = None

    def __post_init__(self) -> None:
        in_idx, res_idx = _validate_linear_slots(
            self.op.residual,
            self.input_index,
            self.residual_index,
            in_features=self.op.problem.in_features,
            out_features=self.op.problem.out_features,
        )
        object.__setattr__(self, "input_index", in_idx)
        object.__setattr__(self, "residual_index", res_idx)
        super().__post_init__()

    def build_plan(self) -> KernelPlan:
        spec = self.op.weighted_spec(
            name=self.name,
            weight_name=self.weight_name,
            input_index=self.input_index,
            residual_index=self.residual_index,
        )
        return self.op._plan_for(spec, input_index=self.input_index)

    @property
    def layout(self) -> LinearLayout:
        return self.op.layout

    @property
    def implementation(self) -> str:
        return self.op.implementation

    @property
    def variant(self) -> str:
        return self.op.variant

    def build(
        self,
        *,
        projection_node: int | None = None,
        activation_node: int | None = None,
        residual_node: int | None = None,
    ) -> Kernel:
        if isinstance(self.op, LinearOp):
            entry = self.from_file(Path(__file__).with_name("csrc") / "linear.cpp", op_kind="linear")
            if projection_node is None:
                return entry
            # This entire translation unit implements the single live Linear expression.
            locations = tuple((i, projection_node) for i in range(1, len(entry.source.splitlines()) + 1))
            return replace(entry, source_map=locations)
        return emit_base(
            self,
            projection_node=projection_node,
            activation_node=activation_node,
            residual_node=residual_node,
        )


def resolve_linear(
    problem: LinearProblem,
    *,
    weight: WeightSpec | None = None,
    activation: str | None = None,
    residual: bool = False,
    schedule: LinearSchedule = LinearSchedule(),
    implementation: str = "auto",
    name: str = "linear",
    weight_name: str = "weight",
    input_index: int = 0,
    residual_index: int | None = None,
) -> LinearPlan:
    """Resolve one [N,K] matrix and its optional epilogue. No implicit requantization."""
    if not isinstance(problem, LinearProblem):
        raise TypeError("Expected a LinearProblem")
    if implementation not in ("auto", "base", "stream_gemm_w8"):
        raise ValueError(f"Unknown Linear implementation {implementation!r}")
    # Only the bare 512-row projection has an existing specialized entry.
    if implementation == "auto":
        implementation = "stream_gemm_w8" if problem.rows == 512 and activation is None and not residual else "base"
    entry = LinearOp if implementation == "stream_gemm_w8" else Projection
    op = entry(problem, schedule, weight=weight, activation=activation, residual=residual)
    return LinearPlan(
        op,
        name=name,
        weight_name=weight_name,
        input_index=input_index,
        residual_index=residual_index,
    )
