"""Select an XH2 lowering from the live DSL program, input shapes and schedule."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..recipe import Kernel
from ..spec import KernelSpecV2
from ..weights import WeightSpec
from ..xh2.lut import ACTIVATION_PRESETS
from .elementwise import MapPlan, plan_map
from .frontend import ROW_OPS, Program
from .rows import RowPlan, plan_rows
from .schedules import FfnSchedule, ProjectionSchedule, Schedule, ScheduleSpec, normalize_schedule
from .shapes import ResolvedShape, check_primary_shape, primary_shape


if TYPE_CHECKING:
    from ..ops.ffn.fused import FusedSwiGLUOp
    from ..ops.linear import LinearPlan


@dataclass(frozen=True)
class ProjectionPlan:
    op: LinearPlan
    schedule: ProjectionSchedule
    projection_node: int
    activation_node: int | None
    residual_node: int | None = None
    input_param: int = 0
    weight_param: int = 1
    residual_param: int | None = None
    engines = ("te",)

    @property
    def spec(self) -> KernelSpecV2:
        return self.op.spec()

    @property
    def variant(self) -> str:
        return self.op.variant

    def resources(self) -> dict:
        return self.op.layout.describe()

    def command_sources(self) -> dict[str, int]:
        """Only claim engines whose commands belong to a single expression in this plan."""
        sources = {"TE": self.projection_node}
        if self.activation_node is not None:
            sources["NL_FP"] = self.activation_node
        if self.residual_node is not None:
            sources["VEC_ADD_SUB"] = self.residual_node
        return sources

    def emit(self, program: Program) -> Kernel:
        return self.op.build(
            projection_node=self.projection_node,
            activation_node=self.activation_node,
            residual_node=self.residual_node,
        )


@dataclass(frozen=True)
class FfnPlan:
    op: FusedSwiGLUOp
    schedule: FfnSchedule
    input_param: int
    gate_param: int
    up_param: int
    down_param: int
    gate_node: int
    up_node: int
    activation_node: int
    mul_node: int
    down_node: int
    name: str
    engines = ("ffn",)

    @property
    def spec(self) -> KernelSpecV2:
        return self.op.spec(name=self.name)

    @property
    def variant(self) -> str:
        return self.op.variant

    @property
    def execution(self):
        return self.op.execution

    def resources(self) -> dict:
        p = self.op.problem
        s = self.op.schedule
        return dict(
            weight_bytes=p.weight_size,
            **self.op.sm_layout.describe(),
            execution=self.op.execution.summary(),
            stripe=s.stripe,
            down_stripe=s.down_stripe or p.hidden_size,
            gate_parts=s.gate_parts,
            down_parts=s.down_parts,
            exchange=s.exchange,
            prefetch=s.prefetch,
            slots=s.slots,
            pack_vps=s.pack_vps,
        )

    def command_sources(self) -> dict[str, int]:
        return {"NL_FP": self.activation_node, "VEC_MUL": self.mul_node}

    def emit(self, program: Program) -> Kernel:
        return self.op.build(name=self.name)


TargetPlan = MapPlan | RowPlan | ProjectionPlan | FfnPlan


def _is_input(program: Program, index: int) -> bool:
    return program.nodes[index].op == "input"


def _is_zero(program: Program, index: int) -> bool:
    node = program.nodes[index]
    return node.op == "splat" and node.value == 0.0


def _match_activation(program: Program, index: int) -> tuple[int, str] | None:
    """Match a preset NL activation node, including frontend-lowered relu = maximum(x, 0.0)."""
    node = program.nodes[index]
    if node.op in ACTIVATION_PRESETS and len(node.args) == 1:
        return node.args[0], node.op
    if node.op == "maximum" and len(node.args) == 2:
        lhs, rhs = node.args
        if _is_zero(program, rhs):
            return lhs, "relu"
        if _is_zero(program, lhs):
            return rhs, "relu"
    return None


def _match_projection_graph(
    program: Program,
) -> tuple[int, int, int | None, int, int | None, int | None, str | None] | None:
    """Match [r +] [act(] linear(x, w) [)] returning (x, w, r, proj, act_node, res_node, act_name)."""
    if len(program.results) != 1:
        return None
    root = program.results[0]
    root_node = program.nodes[root]
    residual_node: int | None = None
    residual_param: int | None = None
    core = root
    if root_node.op == "add":
        lhs, rhs = root_node.args
        if _is_input(program, rhs) and not _is_input(program, lhs):
            core, residual_param = lhs, rhs
        elif _is_input(program, lhs) and not _is_input(program, rhs):
            core, residual_param = rhs, lhs
        else:
            return None
        residual_node = root

    activation: str | None = None
    activation_node: int | None = None
    projection = core
    if matched_act := _match_activation(program, core):
        projection, activation = matched_act
        activation_node = core

    proj_node = program.nodes[projection]
    if proj_node.op != "linear" or len(proj_node.args) != 2:
        return None
    x_param, w_param = proj_node.args
    if not (_is_input(program, x_param) and _is_input(program, w_param)) or x_param == w_param:
        return None
    if residual_param == w_param:
        return None
    expected_params = {x_param, w_param}
    if residual_param is not None:
        expected_params.add(residual_param)
    live_inputs = {i for i in program.live() if _is_input(program, i)}
    if live_inputs != expected_params or len(program.names) != len(expected_params):
        return None
    return x_param, w_param, residual_param, projection, activation_node, residual_node, activation


def _match_ffn_graph(program: Program) -> tuple[int, int, int, int, int, int, int, int, int, str] | None:
    """Match linear(act(linear(x, wg)) * linear(x, wu), wd) with commutative multiply."""
    if len(program.results) != 1 or len(program.names) != 4:
        return None
    down_id = program.results[0]
    down_node = program.nodes[down_id]
    if down_node.op != "linear" or len(down_node.args) != 2:
        return None
    mul_id, down_param = down_node.args
    if not _is_input(program, down_param):
        return None
    mul_node = program.nodes[mul_id]
    if mul_node.op != "mul" or len(mul_node.args) != 2:
        return None
    a_id, b_id = mul_node.args
    a_node, b_node = program.nodes[a_id], program.nodes[b_id]
    if (act_match := _match_activation(program, a_id)) is not None and b_node.op == "linear":
        act_id, up_id = a_id, b_id
    elif (act_match := _match_activation(program, b_id)) is not None and a_node.op == "linear":
        act_id, up_id = b_id, a_id
    else:
        return None
    gate_id, activation = act_match
    gate_node = program.nodes[gate_id]
    up_node = program.nodes[up_id]
    if gate_node.op != "linear" or up_node.op != "linear":
        return None
    x_g, gate_param = gate_node.args
    x_u, up_param = up_node.args
    if x_g != x_u or not _is_input(program, x_g):
        return None
    if not (_is_input(program, gate_param) and _is_input(program, up_param)):
        return None
    if len({x_g, gate_param, up_param, down_param}) != 4:
        return None
    return x_g, gate_param, up_param, down_param, gate_id, up_id, act_id, mul_id, down_id, activation


def _plan_projection(
    program: Program,
    name: str,
    shape: ResolvedShape,
    schedule: ScheduleSpec,
    out_features: int | None,
    weights: tuple[tuple[str, WeightSpec], ...],
    implementation: str,
) -> ProjectionPlan:
    from ..ops.linear import LinearProblem, LinearSchedule, resolve_linear

    matched = _match_projection_graph(program)
    if matched is None:
        raise ValueError(
            "TE projection expects tl.linear(x, weight) with an optional preset activation and optional residual add"
        )
    x_param, w_param, residual_param, projection, activation_node, residual_node, activation = matched
    weight_name = program.names[w_param]
    if weights and (len(weights) != 1 or weights[0][0] != weight_name):
        raise ValueError(f"Expected one Linear weight named {weight_name!r}")
    weight = weights[0][1] if weights else None
    if isinstance(schedule, ProjectionSchedule):
        pack_vps = schedule.pack_vps
    elif isinstance(schedule, Schedule) and schedule.chunk is None and schedule.stripes is None:
        pack_vps = schedule.pack_vps
    else:
        raise ValueError("TE projection requires a ProjectionSchedule")

    data_params = [i for i in range(len(program.names)) if i != w_param]
    input_index = data_params.index(x_param)
    residual_index = data_params.index(residual_param) if residual_param is not None else None

    if isinstance(shape, dict):
        x_shape = shape[program.names[x_param]]
        check_primary_shape(x_shape)
        if weight_name in shape:
            w_shape = shape[weight_name]
            if len(w_shape) != 2 or w_shape[1] != x_shape[2]:
                raise ValueError(f"linear weight must have shape (out_features, {x_shape[2]}), got {w_shape}")
            if out_features is not None and out_features != w_shape[0]:
                raise ValueError(f"out_features={out_features} disagrees with weight shape {w_shape}")
            out_features = w_shape[0]
        elif out_features is None:
            if weight is None:
                raise ValueError("TE projection requires out_features or a logical weight")
            out_features = weight.shape[0]
        if residual_param is not None and residual_param != x_param:
            r_name = program.names[residual_param]
            if r_name in shape and shape[r_name] != (x_shape[0], x_shape[1], out_features):
                raise ValueError(
                    f"residual {r_name!r} must have shape {(x_shape[0], x_shape[1], out_features)}, got {shape[r_name]}"
                )
        primary = x_shape
    else:
        if out_features is None:
            if weight is None:
                raise ValueError("TE projection requires out_features or a logical weight")
            out_features = weight.shape[0]
        primary = shape

    op = resolve_linear(
        LinearProblem(primary[1], primary[2], out_features),
        weight=weight,
        activation=activation,
        residual=residual_param is not None,
        schedule=LinearSchedule(pack_vps),
        implementation=implementation,
        name=name,
        weight_name=weight_name,
        input_index=input_index,
        residual_index=residual_index,
    )
    return ProjectionPlan(
        op,
        ProjectionSchedule(pack_vps),
        projection,
        activation_node,
        residual_node=residual_node,
        input_param=x_param,
        weight_param=w_param,
        residual_param=residual_param,
    )


def _plan_ffn(
    program: Program,
    name: str,
    shape: ResolvedShape,
    schedule: ScheduleSpec,
    out_features: int | None,
    weights: tuple[tuple[str, WeightSpec], ...],
    implementation: str,
) -> FfnPlan:
    from ..ops.ffn.fused import FusedSwiGLUOp, FusedSwiGLUProblem, default_ffn_schedule

    if out_features is not None:
        raise ValueError("out_features is not supported by a fused gated FFN")
    if implementation not in ("auto", "fused_ffn"):
        raise ValueError("implementation selection is not supported by a fused gated FFN")
    matched = _match_ffn_graph(program)
    if matched is None:
        raise ValueError("Fused gated FFN expects tl.linear(act(tl.linear(x, w_gate)) * tl.linear(x, w_up), w_down)")
    x_param, gate_param, up_param, down_param, gate_id, up_id, act_id, mul_id, down_id, activation = matched
    weight_names = (program.names[gate_param], program.names[up_param], program.names[down_param])

    weight_map = dict(weights)
    if weights and set(weight_map) != set(weight_names):
        raise ValueError(f"Expected FFN weights named {weight_names!r}")
    for w_name, spec in weight_map.items():
        if not isinstance(spec, WeightSpec):
            raise TypeError(f"Expected a WeightSpec for {w_name!r}")
        if spec.kind != "linear":
            raise ValueError(f"FFN weight {w_name!r} must have kind 'linear', got {spec.kind!r}")
        if spec.quant.bits != 8:
            raise ValueError(f"Unsupported SSFP{spec.quant.bits} for fused FFN weight {w_name!r}; expected W8")

    if isinstance(schedule, FfnSchedule):
        ffn_sched = schedule
    elif isinstance(schedule, Schedule) and schedule == Schedule():
        ffn_sched = FfnSchedule()
    else:
        raise ValueError("Fused gated FFN requires an FfnSchedule")

    x_name = program.names[x_param]
    if isinstance(shape, dict):
        x_shape = shape[x_name]
        check_primary_shape(x_shape)
        rows, hidden = x_shape[1], x_shape[2]
        gate_shape = shape.get(weight_names[0]) or (
            weight_map[weight_names[0]].shape if weight_names[0] in weight_map else None
        )
        up_shape = shape.get(weight_names[1]) or (
            weight_map[weight_names[1]].shape if weight_names[1] in weight_map else None
        )
        down_shape = shape.get(weight_names[2]) or (
            weight_map[weight_names[2]].shape if weight_names[2] in weight_map else None
        )
    else:
        rows, hidden = shape[1], shape[2]
        if not weight_map:
            raise ValueError("Fused gated FFN requires shape dict or logical weights for (gate, up, down)")
        gate_shape = weight_map[weight_names[0]].shape
        up_shape = weight_map[weight_names[1]].shape
        down_shape = weight_map[weight_names[2]].shape

    if gate_shape is None or up_shape is None or down_shape is None:
        raise ValueError("Fused gated FFN requires shapes for all three weights (gate, up, down)")
    if len(gate_shape) != 2 or len(up_shape) != 2 or len(down_shape) != 2:
        raise ValueError("FFN weight shapes must be 2D (out_features, in_features)")
    intermediate = gate_shape[0]
    if gate_shape != (intermediate, hidden) or up_shape != (intermediate, hidden):
        raise ValueError(
            f"gate/up weights must have shape ({intermediate}, {hidden}), got gate={gate_shape}, up={up_shape}"
        )
    if down_shape != (hidden, intermediate):
        raise ValueError(f"down weight must have shape ({hidden}, {intermediate}), got {down_shape}")
    for w_name, expected in zip(weight_names, (gate_shape, up_shape, down_shape), strict=True):
        if w_name in weight_map and weight_map[w_name].shape != expected:
            raise ValueError(f"FFN weight {w_name!r} shape {weight_map[w_name].shape} disagrees with {expected}")

    problem = FusedSwiGLUProblem(rows, hidden, intermediate, activation=activation)
    resolved = default_ffn_schedule(
        problem,
        stripe=ffn_sched.stripe,
        gate_parts=ffn_sched.gate_parts,
        down_parts=ffn_sched.down_parts,
        exchange=ffn_sched.exchange,
        prefetch=ffn_sched.prefetch,
        slots=ffn_sched.slots,
        pack_vps=ffn_sched.pack_vps,
        down_stripe=ffn_sched.down_stripe,
    )
    op = FusedSwiGLUOp(problem, resolved, weight_names=weight_names)
    explicit = FfnSchedule(
        stripe=resolved.stripe,
        gate_parts=resolved.gate_parts,
        down_parts=resolved.down_parts,
        exchange=resolved.exchange,
        prefetch=resolved.prefetch,
        slots=resolved.slots,
        pack_vps=resolved.pack_vps,
        down_stripe=resolved.down_stripe or hidden,
    )
    return FfnPlan(
        op=op,
        schedule=explicit,
        input_param=x_param,
        gate_param=gate_param,
        up_param=up_param,
        down_param=down_param,
        gate_node=gate_id,
        up_node=up_id,
        activation_node=act_id,
        mul_node=mul_id,
        down_node=down_id,
        name=name,
    )


def resolve(
    program: Program,
    name: str,
    shape: ResolvedShape,
    schedule: ScheduleSpec,
    out_features: int | None,
    weights: tuple[tuple[str, WeightSpec], ...] = (),
    implementation: str = "auto",
) -> TargetPlan:
    """Plan a fixed-shape program without running the SDK or the host reference."""
    schedule = normalize_schedule(schedule)
    if not isinstance(shape, dict):
        check_primary_shape(shape)

    ops = {program.nodes[i].op for i in program.live()}
    if "linear" in ops:
        linear_count = sum(1 for i in program.live() if program.nodes[i].op == "linear")
        if linear_count == 3:
            return _plan_ffn(program, name, shape, schedule, out_features, weights, implementation)
        return _plan_projection(program, name, shape, schedule, out_features, weights, implementation)
    if weights or implementation != "auto":
        raise ValueError("Logical weight specs and implementation selection require a TE projection")
    if out_features is not None:
        raise ValueError("out_features requires a TE projection")

    if isinstance(shape, dict):
        inputs = shape
        primary = primary_shape(inputs)
        has_broadcast = any(s != primary for s in inputs.values())
    else:
        inputs = None
        primary = shape
        has_broadcast = False

    if ops & ROW_OPS or has_broadcast:
        return plan_rows(program, name, primary, schedule=schedule, input_shapes=inputs)
    return plan_map(program, name, primary, schedule)
