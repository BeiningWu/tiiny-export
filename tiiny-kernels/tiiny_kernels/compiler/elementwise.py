"""Static lowering to RVV, the VP pipeline or a specialized gated activation."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import prod
from pathlib import Path
from typing import TYPE_CHECKING

from ..recipe import Kernel
from ..spec import KernelSpec, KernelSpecV2, Port, make_spec
from .frontend import Program
from .pipeline import Pipeline, plan_pipeline
from .schedules import (
    FfnSchedule,
    ProjectionSchedule,
    RowSchedule,
    RvvSchedule,
    Schedule,
    ScheduleSpec,
    VpPipelineSchedule,
)
from .shapes import Shape
from .tables import TABLE_OPS, table


if TYPE_CHECKING:
    from ..ops.ffn import SwiGLUOp


def is_swiglu(program: Program) -> bool:
    if len(program.names) != 2 or len(program.results) != 1:
        return False
    root = program.nodes[program.results[0]]
    if root.op != "mul":
        return False
    a, b = root.args
    if b != 1:
        a, b = b, a
    activation = program.nodes[a]
    return b == 1 and activation.op == "silu" and activation.args == (0,)


def default_stripes(program: Program, total: int) -> int | None:
    # Two inputs, one temporary and one output. Use 32 KiB per slot and tile
    # in the measured range for (x + y) * y and x + y * scalar.
    if len(program.names) != 2 or len(program.results) != 1:
        return None
    stripes, remainder = divmod(total, 4 * 32768)
    if remainder or stripes % 2 or not 8 <= stripes <= 32:
        return None
    root = program.nodes[program.results[0]]
    if root.op not in ("mul", "add"):
        return None
    for a, b in (root.args, root.args[::-1]):
        inner = program.nodes[a]
        if b not in (0, 1):
            continue
        if root.op == "mul" and inner.op == "add" and set(inner.args) == {0, 1}:
            return stripes
        if root.op == "add" and inner.op == "mul" and 1 - b in inner.args:
            if any(program.nodes[i].op == "splat" for i in inner.args):
                return stripes
    return None


@dataclass(frozen=True)
class MapPlan:
    """Resolved geometry shared by resource inspection and C++ emission."""

    spec: KernelSpec | KernelSpecV2
    schedule: ScheduleSpec
    variant: str
    pipeline: Pipeline | None = None
    lookup: int | None = None
    lut: Path | bytes | None = None
    swiglu: SwiGLUOp | None = None

    @property
    def engines(self) -> tuple[str, ...]:
        return ("rvv", "vp4") if len(self.spec.outputs) == 1 and self.spec.lut_header is None else ("rvv",)

    def resources(self) -> dict:
        if self.swiglu is not None:
            return dict(**self.swiglu.sm_layout.describe(), execution=self.swiglu.execution.summary())
        if self.pipeline is not None:
            return self.pipeline.describe()
        if not isinstance(self.schedule, RvvSchedule):
            return {"sm_bytes_per_tile": None}
        total = prod(self.spec.output.shape)
        chunk = self.schedule.elements(total)
        chunks = (total + chunk - 1) // chunk
        banks = 5 if self.lookup is not None else max(len(self.spec.inputs), len(self.spec.outputs))
        return dict(
            tile_count=min(8, chunks),
            chunk_elements=chunk,
            last_chunk_elements=total - (chunks - 1) * chunk,
            sm_bytes_per_tile=banks * 65536,
            load_commands=chunks * len(self.spec.inputs) if self.lookup is None else None,
            store_commands=chunks * len(self.spec.outputs),
        )

    def emit(self, program: Program) -> Kernel:
        if self.swiglu is not None:
            return replace(self.swiglu.build(), name=self.spec.name, rv0_safe=True)

        from . import map_templates

        if self.pipeline is not None:
            code = map_templates.vp_pipeline(self.pipeline)
        else:
            total = prod(self.spec.output.shape)
            chunk = self.schedule.elements(total)
            if self.lookup is None and len(program.results) == 1:
                code = map_templates.rvv_map(program, total, chunk)
            else:
                code = map_templates.rvv_tiles(program, total, chunk, self.lookup)
        return code.recipe(self.spec, "map", self.variant, self.lut)


def plan_map(program: Program, name: str, shape: Shape, schedule: ScheduleSpec) -> MapPlan:
    """Resolve elementwise shapes, execution engine and scratch space before emitting code."""
    rows, width = shape[1:]
    total = prod(shape)
    arity = len(program.names)
    if arity > 4:
        raise ValueError("elementwise kernels support at most 4 inputs")
    resolved = schedule.resolve() if isinstance(schedule, Schedule) else schedule
    if isinstance(resolved, ProjectionSchedule):
        raise ValueError("pack_vps is only supported by a TE projection")
    if isinstance(resolved, FfnSchedule):
        raise ValueError("FfnSchedule is only supported by a fused gated FFN")
    if isinstance(resolved, RowSchedule):
        raise ValueError("elementwise kernels require an RVV or VP pipeline schedule")
    block = 128 if width % 128 == 0 else 64
    port = Port(shape, f"{block}C", (1, 1, block))
    if resolved is None:
        stripes = default_stripes(program, total)
        if stripes is not None:
            resolved = VpPipelineSchedule(stripes)
    if isinstance(resolved, VpPipelineSchedule):
        pipeline = plan_pipeline(program, total, resolved)
        return MapPlan(KernelSpec(name, (port,) * arity, port), resolved, "vp4", pipeline=pipeline)
    if is_swiglu(program) and resolved is None and width % 128 == 0 and total % 4096 == 0:
        from ..ops.ffn import SwiGLUOp

        try:
            op = SwiGLUOp(rows, width)
        except ValueError:
            # Some shapes need padding to split evenly across all four VPs. Use RVV instead.
            pass
        else:
            return MapPlan(op.spec(name=name), Schedule(), op.plan.variant, swiglu=op)
    chunk = (resolved or RvvSchedule()).elements(total)
    lookups = [i for i in program.live() if program.nodes[i].op in TABLE_OPS]
    if len(lookups) > 1:
        raise ValueError("one distinct nonlinear lookup per kernel is supported")
    lookup = lookups[0] if lookups else None
    lut, descriptor = table(program.nodes[lookup].op) if lookup is not None else (None, None)
    spec = make_spec(name, (port,) * arity, (port,) * len(program.results), lut_header=descriptor)
    return MapPlan(spec, RvvSchedule(chunk), "nl_rvv" if lookups else "rvv", lookup=lookup, lut=lut)


def lower_map(program: Program, name: str, shape: Shape, schedule: ScheduleSpec) -> Kernel:
    """Lower an explicitly selected map to its source-backed recipe."""
    return plan_map(program, name, shape, schedule).emit(program)
