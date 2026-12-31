"""A validated, editable XH2 execution plan. No C++ emission or device SDK is needed for inspection."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

from ..kernel_op import KernelOp
from ..recipe import Kernel
from ..spec import KernelSpec, KernelSpecV2, describe_spec
from ..weights import WeightSpec
from .elementwise import MapPlan
from .frontend import Program
from .lowering import FfnPlan, ProjectionPlan, TargetPlan, resolve
from .rows import RowPlan
from .schedules import (
    ProjectionSchedule,
    RowSchedule,
    RvvSchedule,
    ScheduleError,
    ScheduleSpec,
    VpPipelineSchedule,
    parse_schedule,
    schedule_dict,
    schedule_schema,
)
from .shapes import NormalizedShape, RowValue, infer_rows, unpack_shape


if TYPE_CHECKING:
    import numpy as np
    import tiiny_ir as tir

    from ..xh2.execution import ExecutionPlan
    from ..xh2.resources import SmLayout
    from ..xh2.weights import WeightLayout
    from .api import KernelFunction


def data_input_names(program: Program, spec: KernelSpec | KernelSpecV2) -> tuple[str, ...]:
    """Preserve declaration order after moving read-only operands to the weight table."""
    weights = dict(spec.weights) if isinstance(spec, KernelSpecV2) else {}
    return tuple(name for name in program.names if name not in weights)


@dataclass(frozen=True)
class Plan(KernelOp):
    """A fixed shape and validated physical schedule. Edits return a new plan."""

    function: KernelFunction = field(compare=False)
    shape: NormalizedShape
    schedule: ScheduleSpec
    out_features: int | None
    weights: tuple[tuple[str, WeightSpec], ...] = ()
    implementation: str = "auto"
    _identity: tuple[str, Program] = field(init=False, repr=False)
    _target: TargetPlan = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        # Factories may recreate the Python function for each bucket or worker.
        program = self.function.program
        object.__setattr__(self, "_identity", (self.function.name, program))
        shape = unpack_shape(self.shape)
        try:
            target = resolve(
                program, self.name, shape, self.schedule, self.out_features, self.weights, self.implementation
            )
        except ValueError as exc:
            code = self.function.reference.__code__
            message = f"{code.co_filename}:{code.co_firstlineno}: {self.name}{shape} {self.schedule}: {exc}"
            if isinstance(exc, ScheduleError):
                raise ScheduleError(exc.code, message, exc.constraint, exc.next_action, **exc.actual) from exc
            raise ValueError(message) from exc
        object.__setattr__(self, "_target", target)
        if isinstance(target, (ProjectionPlan, FfnPlan)):
            impl = target.op.implementation if isinstance(target, ProjectionPlan) else "fused_ffn"
            object.__setattr__(self, "implementation", impl)

    @property
    def name(self) -> str:
        return self._identity[0]

    @property
    def program(self) -> Program:
        return self._identity[1]

    @property
    def input_names(self) -> tuple[str, ...]:
        return data_input_names(self.program, self.spec())

    @property
    def parameters(self) -> dict:
        """Resolved schedule including automatic tile sizes."""
        return schedule_dict(self._target.schedule)

    @property
    def variant(self) -> str:
        return self._target.variant

    @property
    def _specialization(self) -> KernelOp | None:
        """Return the existing operator used by this lowering, if any."""
        if isinstance(self._target, (ProjectionPlan, FfnPlan)):
            return self._target.op
        if isinstance(self._target, RowPlan):
            return self._target.residual
        return self._target.swiglu

    @property
    def sm_layout(self) -> SmLayout | None:
        """Physical allocations shared by the target header and its command trace."""
        if isinstance(self._target, MapPlan) and self._target.pipeline is not None:
            return self._target.pipeline.sm
        op = self._specialization
        return op.sm_layout if op is not None else None

    @property
    def execution(self) -> ExecutionPlan | None:
        """Tile-local command groups for the selected lowering."""
        target = self._target
        if isinstance(target, MapPlan) and target.pipeline is not None:
            return target.pipeline.execution
        op = self._specialization
        return op.execution if op is not None else None

    @property
    def weight_layouts(self) -> tuple[tuple[str, WeightLayout], ...]:
        """Physical layouts for logical weights. Ordinary read-only tensors need no packer."""
        if isinstance(self._target, (ProjectionPlan, FfnPlan)):
            return self._target.op.weight_layouts
        return ()

    def spec(self) -> KernelSpec | KernelSpecV2:
        """Return the resolved ABI without generating C++."""
        return self._target.spec

    def edit(self, **changes: object) -> Plan:
        """Update fields on the current engine, or select a different one with fresh defaults."""
        parameters = self.parameters
        if changes.get("engine", parameters["engine"]) != parameters["engine"]:
            parameters = {}
        return replace(self, schedule=parse_schedule({**parameters, **changes}))

    def candidates(self) -> tuple[ScheduleSpec, ...]:
        """Small deterministic search space filtered by the actual planner."""
        engines = self._target.engines
        choices: list[ScheduleSpec] = []
        if "vp4" in engines:
            choices.extend(VpPipelineSchedule(n, stages) for stages in (2, 1) for n in (2, 4, 8, 16, 32))
            choices.extend((VpPipelineSchedule(1, 1), VpPipelineSchedule(3, 1)))
        if "rvv" in engines:
            total = math.prod(self.spec().inputs[0].shape)
            chunk = RvvSchedule().elements(total)
            choices.extend(
                RvvSchedule(n)
                for n in (chunk, chunk // 2, chunk // 4, 2048, 8192, 16384, 32768)
                if 0 < n <= total and n % 32 == 0
            )
        if "row" in engines:
            choices.append(RowSchedule(force_rvv=True))
            choices.extend(RowSchedule(batch=n) for n in (4, 8, 16, 32))
        if "te" in engines:
            choices.extend(ProjectionSchedule(n) for n in (2, 4))
        if "ffn" in engines and isinstance(self._target, FfnPlan):
            base = self._target.schedule
            for prefetch in ("BeforePack", "BeforeGather", "AfterGather"):
                choices.append(replace(base, prefetch=prefetch))
            for exchange in ("SM", "GM"):
                choices.append(replace(base, exchange=exchange))
            for slots in ("Reuse", "Reset", "Separate"):
                choices.append(replace(base, slots=slots))
            for pack_vps in (2, 4):
                choices.append(replace(base, pack_vps=pack_vps))
            shard = self._target.op.problem.shard
            for stripe in (shard, shard // 2, 256):
                if stripe >= 256 and stripe % 256 == 0 and shard % stripe == 0:
                    choices.append(replace(base, stripe=stripe))
        valid = []
        for choice in dict.fromkeys(choices):
            try:
                replace(self, schedule=choice)
            except ValueError:
                continue
            valid.append(choice)
        return tuple(valid)

    def _values(self) -> dict[int, RowValue]:
        spec = self.spec()
        if isinstance(self._target, ProjectionPlan):
            target = self._target
            weight = self.weight_layouts[0][1].weight_spec
            ports = dict(zip(self.input_names, spec.inputs, strict=True))
            values = {
                target.input_param: RowValue(ports[self.program.names[target.input_param]].shape),
                target.weight_param: RowValue(weight.shape, f"ssfp{weight.quant.bits}"),
                target.projection_node: RowValue(spec.output.shape),
            }
            if target.activation_node is not None:
                values[target.activation_node] = RowValue(spec.output.shape)
            if target.residual_param is not None:
                values[target.residual_param] = RowValue(ports[self.program.names[target.residual_param]].shape)
            if target.residual_node is not None:
                values[target.residual_node] = RowValue(spec.output.shape)
            for node_id in self.program.live():
                if self.program.nodes[node_id].op == "splat":
                    values[node_id] = RowValue(())
            return values
        if isinstance(self._target, FfnPlan):
            target = self._target
            gate, up, down = (layout.weight_spec.shape for _, layout in self.weight_layouts)
            in_shape = spec.inputs[0].shape
            inter_shape = (in_shape[0], in_shape[1], gate[0])
            values = {
                target.input_param: RowValue(in_shape),
                target.gate_param: RowValue(gate, "ssfp8"),
                target.up_param: RowValue(up, "ssfp8"),
                target.down_param: RowValue(down, "ssfp8"),
                target.gate_node: RowValue(inter_shape),
                target.up_node: RowValue(inter_shape),
                target.activation_node: RowValue(inter_shape),
                target.mul_node: RowValue(inter_shape),
                target.down_node: RowValue(spec.output.shape),
            }
            for node_id in self.program.live():
                if self.program.nodes[node_id].op == "splat":
                    values[node_id] = RowValue(())
            return values
        ports = dict(zip(self.input_names, spec.inputs, strict=True))
        if isinstance(spec, KernelSpecV2):
            ports.update(spec.weights)
        shapes = [ports[name].shape for name in self.program.names]
        return infer_rows(self.program, shapes, max(shape[-1] for shape in shapes))

    def describe(self) -> dict:
        """Describe live typed expressions, supported parameters, allocated resources and source locations."""
        values = self._values()
        nodes = []
        for index in self.program.live():
            expr = self.program.nodes[index]
            nodes.append(dict(id=index, op=expr.op, args=expr.args, value=expr.value, **asdict(values[index])))
        description = dict(
            target="xh2",
            name=self.name,
            arguments=self.program.names,
            inputs=self.input_names,
            results=self.program.results,
            expressions=nodes,
            abi=describe_spec(self.spec()),
            variant=self.variant,
            schedule=self.parameters,
            resources=self._target.resources(),
        )
        if isinstance(self._target, (ProjectionPlan, FfnPlan)):
            description["implementation"] = self.implementation
            description["weights"] = {name: layout.weight_spec.to_dict() for name, layout in self.weight_layouts}
        # Moving the source file or inserting comments must not invalidate proposals.
        payload = json.dumps(description, sort_keys=True, allow_nan=False)
        description["plan_id"] = hashlib.sha256(payload.encode()).hexdigest()
        if isinstance(self._target, (ProjectionPlan, FfnPlan)):
            description["command_sources"] = self._target.command_sources()
        description["parameters"] = schedule_schema(self._target.engines)
        description["file"] = self.function.reference.__code__.co_filename
        for node in nodes:
            node["line"] = self.program.nodes[node["id"]].line
        return description

    def build(self) -> Kernel:
        """Emit exactly the plan that was inspected."""
        kernel = self._target.emit(self.program)
        if kernel.spec != self.spec() or kernel.variant != self.variant:
            raise RuntimeError("lowering changed the planned kernel ABI or variant")
        if kernel.execution is None and self.execution is not None:
            kernel = replace(kernel, execution=self.execution, sm_layout=self.sm_layout)
        return kernel

    def export(
        self,
        output_dir: str | Path,
        *,
        cache: str | Path,
        weights: Mapping[str, np.ndarray] | None = None,
        input_names: Sequence[str] | None = None,
    ) -> tir.Artifact:
        """Export a standalone HMM, defaulting to the DSL function's data parameter names."""
        names = self.input_names if input_names is None else input_names
        return self.build().export(output_dir, cache=cache, weights=weights, input_names=names)
