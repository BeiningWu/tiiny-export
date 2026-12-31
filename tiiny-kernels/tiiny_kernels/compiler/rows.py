"""Last-axis row schedules with FP32 dot products, broadcast inputs and composable norms."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from ..recipe import Kernel
from ..spec import KernelSpec, KernelSpecV2, Port, make_spec
from .frontend import REDUCTIONS, Program
from .row_layout import RowLayout, plan_row_layout
from .schedules import RowSchedule, Schedule, ScheduleSpec
from .shapes import Shape
from .tables import TABLE_OPS, table


if TYPE_CHECKING:
    from ..ops.normalization import ResidualRMSNormOp


@dataclass(frozen=True)
class RowPlan:
    spec: KernelSpec | KernelSpecV2
    schedule: RowSchedule
    shape: Shape
    variant: str
    layout: RowLayout | None = None
    lut: Path | bytes | None = None
    reduction: int | None = None
    norm: int | None = None
    lookup: int | None = None
    batch: int | None = None
    residual: ResidualRMSNormOp | None = None

    @property
    def engines(self) -> tuple[str, ...]:
        return ("row",) if self.batch is not None else ()

    def resources(self) -> dict:
        sm = self.residual.sm_layout if self.residual else None
        return dict(
            row_bytes=self.shape[2] * 2,
            batch_rows=self.batch,
            broadcast_mask=self.layout.broadcast_mask if self.layout else None,
            row_scalar_mask=self.layout.row_scalar_mask if self.layout else None,
            **(sm.describe() if sm else {"sm_bytes_per_tile": None}),
        )

    def emit(self, program: Program) -> Kernel:
        if self.residual is not None:
            recipe = self.residual.build(name=self.spec.name)
            # The single call site in the shared entry belongs to the DSL's reduction expression.
            calls = tuple(
                (line, program.results[0])
                for line, text in enumerate(recipe.source.splitlines(), 1)
                if "tiiny::row::normalize<" in text
            )
            return replace(recipe, source_map=calls)

        from . import row_templates

        code = row_templates.render(program, self)
        return code.recipe(self.spec, "row_reduce", self.variant, self.lut)


def _standalone(
    program: Program, name: str, shape: Shape, schedule: RowSchedule, input_shapes: dict[str, Shape] | None
) -> RowPlan | None:
    """Use the tuned row kernels only when the expression and all ports match exactly."""
    if len(program.results) != 1:
        return None
    expr = program.nodes[program.results[0]]
    if expr.op not in ("rms_norm", "layer_norm", "residual_rms_norm", "softmax"):
        return None
    if expr.args != tuple(range(len(program.names))):
        return None

    _, rows, width = shape
    residual = expr.op == "residual_rms_norm"
    data_count = 2 if residual else 1
    if input_shapes is not None:
        for i, key in enumerate(program.names):
            expected = shape if i < data_count else (width,)
            if input_shapes[key] != expected:
                return None

    override = schedule.batch is not None or schedule.force_rvv
    if override and expr.op in ("softmax", "layer_norm"):
        raise ValueError("batch and force_rvv are only supported for rms_norm and residual_rms_norm")
    block = 128 if width % 128 == 0 else 64
    full_port = Port(shape, f"{block}C", (1, 1, block))
    if expr.op == "softmax":
        from ..ops.attention.profile import LUT_HEADER, exponent_table

        spec = KernelSpec(name, (full_port,), full_port, lut_header=LUT_HEADER)
        return RowPlan(spec, schedule, shape, expr.op, lut=exponent_table())

    if width % 128:
        raise ValueError("read-only FP16 scale and bias require 128C alignment")
    if residual:
        from ..ops.normalization import ResidualRMSNormOp

        op = ResidualRMSNormOp(rows, width, expr.value, schedule=schedule, weight_name=program.names[-1])
        return RowPlan(op.spec(name=name), schedule, shape, expr.op, batch=op.batch_rows, residual=op)

    weight = Port((width,), "128C", (128,))
    weights = tuple((key, weight) for key in program.names[data_count:])
    data = (full_port,) * data_count
    spec = KernelSpecV2(name=name, inputs=data, outputs=data, weights=weights)
    batch = None
    if expr.op != "layer_norm":
        batch = schedule.resolve_batch(rows, width)
        if expr.value < 1e-9:
            batch = 1
    return RowPlan(spec, schedule, shape, expr.op, batch=batch)


def plan_rows(
    program: Program,
    name: str,
    shape: Shape,
    schedule: ScheduleSpec | None = None,
    *,
    input_shapes: dict[str, Shape] | None = None,
) -> RowPlan:
    """Select a tuned row implementation or plan a fused broadcast and reduction loop."""
    if schedule is None or schedule == Schedule():
        schedule = RowSchedule()
    if not isinstance(schedule, RowSchedule):
        raise ValueError("row reductions require the row schedule")
    width = shape[2]
    if width > 32768:
        raise ValueError("one reduction row must fit a 64 KiB SM bank")

    standalone = _standalone(program, name, shape, schedule, input_shapes)
    if standalone is not None:
        return standalone
    if schedule.batch is not None or schedule.force_rvv:
        raise ValueError("batch and force_rvv are only supported for standalone rms_norm and residual_rms_norm")

    arity = len(program.names)
    live = program.live()
    nodes = program.nodes
    if any(nodes[i].op == "residual_rms_norm" for i in live):
        raise ValueError("use h = x + y; return h, tl.rms_norm(h, w) for composable residual RMSNorm")

    norm_ops = [i for i in live if nodes[i].op in ("rms_norm", "layer_norm", "softmax")]
    red_ops = [i for i in live if nodes[i].op in REDUCTIONS]
    table_ops = [i for i in live if nodes[i].op in TABLE_OPS]

    if len(table_ops) > 1:
        raise ValueError("one distinct nonlinear lookup per kernel is supported")
    if len(red_ops) > 1:
        raise ValueError("use a single row reduction followed by an elementwise epilogue")
    if len(norm_ops) > 1:
        raise ValueError("at most one norm or softmax op per kernel is supported")
    if norm_ops and (red_ops or table_ops):
        raise ValueError("norm/softmax cannot be combined with another reduction or nonlinear lookup")
    if red_ops and table_ops:
        raise ValueError("use a single row reduction followed by an elementwise epilogue")

    layout = plan_row_layout(program, shape, input_shapes)
    reduction = red_ops[0] if red_ops else None
    if reduction is not None and nodes[reduction].op == "dot":
        left, right = nodes[reduction].args
        if left >= arity or right >= arity:
            raise ValueError("dot requires two input parameters")
        if layout.scalar_inputs.intersection((left, right)):
            raise ValueError("dot requires full or channel-aligned vector inputs")

    norm = norm_ops[0] if norm_ops else None
    lookup = table_ops[0] if table_ops else None
    lut = descriptor = None
    if norm is not None and nodes[norm].op == "softmax" and not layout.values[norm].scalar:
        from ..ops.attention.profile import LUT_HEADER, exponent_table

        lut, descriptor = exponent_table(), LUT_HEADER
    elif lookup is not None:
        lut, descriptor = table(nodes[lookup].op)
    variant = "nl_broadcast_rvv" if lookup is not None else "broadcast_rvv"
    if norm is not None:
        variant = nodes[norm].op
    if reduction is not None:
        variant = nodes[reduction].op
    spec = make_spec(name, layout.inputs, layout.outputs, weights=layout.weights, lut_header=descriptor)
    return RowPlan(spec, schedule, shape, variant, layout, lut, reduction, norm, lookup)
