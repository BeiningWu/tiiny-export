"""Adapt native XH2 kernels to the Tiiny IR GraphBuilder and Craft capture."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from ..kernel_op import KernelOp, as_kernel
from ..recipe import Kernel
from ..spec import KernelSpec, KernelSpecV2
from .bundle import verify_bundle


if TYPE_CHECKING:
    import tiiny_ir as tir

    _GraphCall = Callable[..., tir.TensorHandle | tuple[tir.TensorHandle, ...]]
    _Weight = tir.ConstantBinding | tir.LayerBinding


def packed_weight_key(layout_sha256: str, declaration_sha256: str) -> str:
    """Identify one registered packing declaration and its consumer's expected layout."""
    if any(
        not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value)
        for value in (layout_sha256, declaration_sha256)
    ):
        raise ValueError("packed weights require layout and declaration SHA-256 digests")
    return f"tk_packed.{layout_sha256}.{declaration_sha256}"


def packed_weight_layout(key: str) -> str | None:
    """Return the layout digest for a managed packed key, leaving ordinary keys alone."""
    prefix, _, suffix = key.partition(".")
    if prefix != "tk_packed":
        return None
    layout, _, declaration = suffix.partition(".")
    packed_weight_key(layout, declaration)
    return layout


def _array_bindings(ports, arrays, layouts, *, keys=None, task_id=None):
    """Bind caller-packed standalone arrays separately from Craft's registered declarations.

    The caller vouches for the physical packing. A byte array alone cannot prove how it was packed.
    Frozen study tasks already identify their weights, so trials need no extra scan of the arrays.
    """
    import tiiny_ir as tir

    layouts = dict(layouts)
    bindings, values = {}, {}
    for name, port in ports.items():
        key = name if keys is None else keys[name]
        value = arrays[name]
        if name in layouts:
            if task_id is None:
                import numpy as np

                value = np.ascontiguousarray(value)
                source = ("array", hashlib.sha256(value).hexdigest())
            else:
                source = ("task", task_id)
            identity = hashlib.sha256(json.dumps((key, source)).encode()).hexdigest()
            key = f"tk_array.{layouts[name]}.{name}.{identity}"
        if key in values:
            raise ValueError("expected distinct graph keys for prepacked weights")
        bindings[name] = tir.ConstantBinding(key, port.spec())
        values[key] = value
    return bindings, values


def storage_layout(port: dict) -> tir.StorageLayout:
    """Normalize a compiled port for physical layout comparisons on V1 and V2 SDKs."""
    from .sdk import storage_layout as _storage_layout

    return _storage_layout(port)


def _stage(directory: Path, spec: KernelSpec | KernelSpecV2, reference=None):
    import tiiny_ir as tir

    if not hasattr(tir, "ExternalStage"):
        raise RuntimeError("tiiny-kernels requires a Tiiny IR SDK with ExternalStage support")
    # Tiiny IR preserves packed edges but reconstructs plain FP16 edges as
    # TensorSpec. Keep the V tail's CacheSpec on the public graph argument.
    operands = spec.operands if isinstance(spec, KernelSpecV2) else spec.inputs
    kwargs = dict(
        directory=directory,
        inputs=tuple(
            tir.TensorSpec(port.shape, port.dtype) if port.cache_role == "v_tail" else port.spec() for port in operands
        ),
        output=spec.output.spec(),
        name=spec.name,
    )
    if spec.writable_inputs:
        kwargs["writable_inputs"] = spec.writable_inputs
    if isinstance(spec, KernelSpecV2):
        if reference is not None:
            raise ValueError("V2 requires an explicit graph boundary")
        if not hasattr(tir, "ExternalStageV2"):
            raise RuntimeError("V2 requires an SDK with ExternalStageV2")
        stage = tir.ExternalStageV2
        if spec.weight_layouts or spec.writable_inputs:
            from .stage import DeclaredStageV2

            stage = DeclaredStageV2
            kwargs["weight_layouts"] = spec.weight_layouts
        return stage(
            **kwargs,
            outputs=tuple(p.spec() for p in spec.outputs),
            weight_names=tuple(name for name, _ in spec.weights),
            workspace_count=len(spec.workspaces),
        )
    if reference is None and not spec.writable_inputs:
        return tir.ExternalStage(**kwargs)

    from .stage import DeclaredStage, ReferencedStage

    if reference is None:
        return DeclaredStage(**kwargs)
    return ReferencedStage(block=reference.block, **kwargs)


def bind(
    directory: str | Path,
    *,
    kernel: KernelSpec | KernelSpecV2 | Kernel | KernelOp,
    reference: tir.Stage | None = None,
    name: str | None = None,
) -> tir.ExternalStage:
    """Attach an archive to a declaration or recipe. A bare spec opts into ABI-only compatibility."""
    if isinstance(kernel, KernelOp):
        return kernel.bind(directory, reference=reference, name=name)
    if not isinstance(kernel, (Kernel, KernelSpec, KernelSpecV2)):
        raise TypeError("bind requires a KernelOp, Kernel or kernel spec")
    if reference is not None and (
        reference.capacity != 1
        or reference.codegen_backend != "cpp-v2"
        or not reference.native_io
        or reference.steps != 1
        or reference.constants
        or reference.layer_ports
        or reference.shared_ports
    ):
        raise ValueError("Expected a single unweighted native cpp-v2 reference stage")
    directory = Path(directory).expanduser().resolve()
    verify_bundle(directory, kernel)
    spec = kernel.spec if isinstance(kernel, Kernel) else kernel
    if name is not None:
        spec = replace(spec, name=name)
    return _stage(directory, spec, reference)


class Registry:
    """Compile and bind cached device archives through the XH2 SDK's ExternalStage API."""

    def __init__(self, cache: str | Path) -> None:
        self.cache = Path(cache).expanduser().resolve()

    def compile(self, kernel: Kernel | KernelOp) -> Path:
        """Compile `kernel` into the registry cache and return its verified bundle directory."""
        return as_kernel(kernel).compile(self.cache)

    def stage(
        self, kernel: Kernel | KernelOp, *, reference: tir.Stage | None = None, name: str | None = None
    ) -> tir.ExternalStage:
        """Compile `kernel` and return a Tiiny IR ExternalStage (or ReferencedStage if reference is given)."""
        directory = self.compile(kernel)
        return bind(directory, kernel=kernel, reference=reference, name=name)

    def bind_graph(
        self,
        graph: tir.GraphBuilder,
        kernel: Kernel | KernelOp,
        *,
        weights: Mapping[str, _Weight] | None = None,
        workspaces: Sequence[tir.TensorHandle] | None = None,
    ) -> _GraphCall:
        """Declare stage storage before a loop. Call the returned function inside or outside the loop."""
        return bind_graph(graph, self.stage(as_kernel(kernel)), weights=weights, workspaces=workspaces)

    def prepare(self, program: tir.Program, work: str | Path, *, ncore: int = 2, jobs: int = 2) -> tir.CompiledGraph:
        """Prepare a captured program for export using the XH2 graph cache."""
        import tiiny_ir as tir

        validate_writes(program)
        opts = tir.BuildOptions(ncore=ncore, subgraph_level=0, codegen_backend="cpp-v2", jobs=jobs)
        return tir.prepare(program, options=opts, cache_dir=Path(work).resolve() / "graph")


def _weight_bindings(stage: tir.ExternalStageV2, weights: Mapping[str, _Weight]):
    import tiiny_ir as tir

    if set(weights) != set(stage.weight_names):
        raise ValueError("weight names disagree with the V2 contract")
    layouts = dict(getattr(stage, "weight_layouts", ()))
    specs = stage.inputs[stage.data_count : stage.workspace_start]
    for name, spec in zip(stage.weight_names, specs, strict=True):
        binding = weights[name]
        column = isinstance(binding, getattr(tir, "LayerBinding", ()))
        if not (isinstance(binding, tir.ConstantBinding) or column) or binding.spec != spec:
            raise ValueError(f"weight spec mismatch for {name}")
        for row in binding.rows if column else (binding,):
            layout = packed_weight_layout(row.key)
            match = re.fullmatch(r"tk_array\.([0-9a-f]{64})\.([^.]+)\.[0-9a-f]{64}", row.key)
            if match:
                if column or match[2] != name:
                    raise ValueError(f"invalid standalone array binding for {name}")
                layout = match[1]
            if layout != layouts.get(name):
                raise ValueError(f"packed weight layout mismatch for {name}")
    return tuple(weights[name] for name in stage.weight_names)


def bind_graph(
    graph: tir.GraphBuilder,
    stage: tir.ExternalStage,
    *,
    weights: Mapping[str, _Weight] | None = None,
    workspaces: Sequence[tir.TensorHandle] | None = None,
) -> _GraphCall:
    """Declare shared constants, layer-indexed weights and private V2 scratch before the loop.

    Pass the selected loop index via `layer=` on the returned call when nesting loops.
    Supply the same private graph buffers only to stages whose scratch lifetimes do not overlap.
    """
    import tiiny_ir as tir

    if not isinstance(stage, tir.ExternalStage):
        raise TypeError("bind_graph expects an ExternalStage or ExternalStageV2")
    is_v2 = hasattr(tir, "ExternalStageV2") and isinstance(stage, tir.ExternalStageV2)
    if not is_v2:
        if weights:
            raise ValueError("V1 ExternalStage does not accept read-only weight bindings")
        if workspaces is not None:
            raise ValueError("V1 ExternalStage does not accept workspaces")

        def call_v1(*inputs: tir.TensorHandle, **kwargs) -> tir.TensorHandle | tuple[tir.TensorHandle, ...]:
            """Append one V1 stage invocation."""
            if len(inputs) != len(stage.inputs):
                raise ValueError("wrong number of data inputs")
            return graph.call(stage, *inputs, **kwargs)

        return call_v1
    bindings = _weight_bindings(stage, weights or {})
    specs = stage.inputs[stage.workspace_start :]
    buffers = None if workspaces is None else tuple(workspaces)
    if buffers is not None:
        if len(buffers) != len(specs):
            raise ValueError("wrong number of V2 workspaces")
        for buffer, spec in zip(buffers, specs, strict=True):
            if not isinstance(buffer, tir.TensorHandle) or buffer.owner is not graph:
                raise TypeError("workspaces must be TensorHandles from this GraphBuilder")
            if buffer.spec != spec:
                raise ValueError("workspace spec mismatch")
        if len({buffer.name for buffer in buffers}) != len(buffers):
            raise ValueError("workspace slots must use distinct buffers within one call")
    constants = tuple(graph.constant(binding) for binding in bindings)
    if buffers is None:
        buffers = tuple(graph.buffer(spec) for spec in specs)

    def call(*inputs: tir.TensorHandle, **kwargs) -> tir.TensorHandle | tuple[tir.TensorHandle, ...]:
        """Append one stage invocation, providing only the data operands."""
        if len(inputs) != stage.data_count:
            raise ValueError("wrong number of data inputs")
        return graph.call(stage, *inputs, *constants, *buffers, **kwargs)

    return call


def _iter_flow_ops(body):
    import tiiny_ir as tir

    for op in body:
        yield op
        if isinstance(op, tir.FlowLoop):
            yield from _iter_flow_ops(op.calls)


def _iter_flow_calls(body):
    import tiiny_ir as tir

    return (op for op in _iter_flow_ops(body) if isinstance(op, tir.FlowCall))


def _writable_names(program: tir.Program, call: tir.FlowCall) -> tuple[str, ...]:
    """Resolve declared mutations to dataflow operands. Inline scalars have no kernel ABI."""
    if call.cpp is not None:
        return ()
    stage = program.following[call.stage]
    return tuple(call.inputs[i] for i in getattr(stage, "writable_inputs", ()))


def validate_writes(program: tir.Program, *, stateless: bool = False) -> None:
    """Check declared in-place updates. Stateless replay also requires unchanged graph inputs."""
    flow = program.dataflow
    if flow is None or not any(getattr(stage, "writable_inputs", ()) for stage in program.following):
        return

    import tiiny_ir as tir

    protected = {port.name: "read-only constant" for port, _ in flow.readonly}
    if stateless:
        protected.update((port.name, "graph input") for port in flow.arguments)
        for group in flow.input_partitions:
            protected.update((part.name, "graph input partition") for part in group.parts)

    # A loop length is immutable across the entire schedule, including earlier calls.
    writes = []
    for op in _iter_flow_ops(flow.body):
        if isinstance(op, tir.FlowLoop):
            if op.length is not None:
                protected[op.length] = "runtime loop length"
        else:
            writes.extend(_writable_names(program, op))

    views = {view.tensor.name: view for view in flow.views}
    for name in writes:
        view = views.get(name)
        if view is not None and view.strided_input:
            raise ValueError(f"writable_inputs cannot include read-only strided input view {name!r}")
        source = name if view is None else view.source.name
        if source in protected:
            alias = "" if view is None else f"view {name!r} of "
            raise ValueError(f"writable_inputs cannot include {alias}{protected[source]} {source!r}")


def _replace_flow_call(body, target, replacement):
    import tiiny_ir as tir

    updated = []
    for op in body:
        if op is target:
            updated.append(replacement)
        elif isinstance(op, tir.FlowLoop):
            updated.append(replace(op, calls=_replace_flow_call(op.calls, target, replacement)))
        else:
            updated.append(op)
    return tuple(updated)


def _identity_weight(component: str, binding: tir.ConstantBinding) -> tir.ConstantBinding:
    import tiiny_ir as tir

    recipe = binding.recipe
    if recipe is None:
        return binding
    if recipe.transform != "identity" or recipe.source_spec != binding.spec:
        raise ValueError(f"{component}: {recipe.source_key} is not a dense identity weight")
    return tir.ConstantBinding(recipe.source_key, binding.spec)


def _replacement_weights(component, original, call, weights, weight_fields):
    import tiiny_ir as tir

    slots = original.constants
    if weight_fields is not None:
        if weights is not None:
            raise ValueError(f"{component}: choose weights or weight_fields")
        if slots is None or len(weight_fields) != len(slots.names) or set(weight_fields.values()) != set(slots.names):
            raise ValueError(f"{component}: map every original constant field exactly once")
        bindings = {}
        for name, field in weight_fields.items():
            column = slots.names.index(field)
            rows = tuple(_identity_weight(component, row[column]) for row in slots.rows)
            if all(row == rows[0] for row in rows):
                bindings[name] = rows[0]
            else:
                if not hasattr(tir, "LayerBinding"):
                    raise RuntimeError("per-layer weights require a Tiiny IR SDK with LayerBinding support")
                if call.layer_index is None:
                    raise ValueError(f"{component}: per-layer weights require an active layer loop")
                bindings[name] = tir.LayerBinding(rows)
        return bindings

    weights = weights or {}
    if slots is None:
        row = ()
    else:
        row = slots.rows[0]
        if any(other != row for other in slots.rows[1:]):
            raise ValueError(f"{component}: per-layer weights inside a loop require weight_fields")
    sources = {binding.recipe.source_key if binding.recipe else binding.key: binding for binding in row}
    if len(sources) != len(row):
        raise ValueError(f"{component}: repeated logical weight keys require an explicit graph")
    if set(weights.values()) != set(sources):
        raise ValueError(f"{component}: map every original weight to a V2 argument")
    return {name: _identity_weight(component, sources[key]) for name, key in weights.items()}


def replace_component(
    program: tir.Program,
    component: str,
    stage: tir.ExternalStage,
    *,
    weights: Mapping[str, str] | None = None,
    weight_fields: Mapping[str, str] | None = None,
    weight_bindings: Mapping[str, _Weight] | None = None,
) -> tir.Program:
    """Replace one explicitly named stateless Craft component, preserving data edges and result order.

    Map V2 names to shared checkpoint keys with ``weights``, to original layer dataclass
    fields with ``weight_fields``, or to pre-validated ``ConstantBinding`` / ``LayerBinding``
    instances (including registered ``PackedWeight`` bindings) with ``weight_bindings``.
    Each field mapped via ``weights`` / ``weight_fields`` must be a dense identity weight.
    Private V2 workspaces are allocated once outside the loop.
    """
    import tiiny_ir as tir

    if not isinstance(program, tir.Program) or program.dataflow is None or not isinstance(stage, tir.ExternalStage):
        raise TypeError("replace_component requires a dataflow program and a bound ExternalStage")
    if getattr(stage, "writable_inputs", ()):
        raise ValueError(f"{component}: writable_inputs require an explicit graph with bind_graph")
    flow = program.dataflow
    matches = [i for i, item in enumerate(program.following) if item.name == component]
    if not component or len(matches) != 1:
        raise ValueError(f"expected exactly one component named {component!r}")
    index = matches[0]
    original = program.following[index]
    calls = [op for op in _iter_flow_calls(flow.body) if op.stage == index]
    if len(calls) != 1 or calls[0].cpp is not None or isinstance(original, tir.ExternalStage) or original.ports:
        raise ValueError(f"{component}: expected a stateless, single-call component")
    call = calls[0]
    if call.input_layout is not None or call.output_layout is not None:
        raise ValueError(f"{component}: ExternalStage does not support explicit layout overrides")
    v2 = stage if hasattr(tir, "ExternalStageV2") and isinstance(stage, tir.ExternalStageV2) else None
    inputs = v2.data_count if v2 else len(stage.inputs)
    outputs = len(v2.outputs) if v2 else 1
    if len(call.inputs) != inputs or len(call.outputs) != outputs:
        raise ValueError(f"{component}: data input or output count mismatch")
    known_specs: dict[str, tir.TensorSpec] = {port.name: port.spec for port in flow.arguments}
    known_specs.update({port.name: port.spec for port in flow.buffers})
    known_specs.update({port.name: port.spec for port, _ in flow.readonly})
    known_specs.update({view.tensor.name: view.tensor.spec for view in flow.views})
    for group in (*flow.input_partitions, *flow.result_partitions):
        known_specs[group.tensor.name] = group.tensor.spec
        known_specs.update({part.name: part.spec for part in group.parts})
    for op in _iter_flow_calls(flow.body):
        if op is not call:
            stage_obj = program.following[op.stage]
            if isinstance(stage_obj, tir.ExternalStage):
                op_outputs = (
                    stage_obj.outputs
                    if hasattr(tir, "ExternalStageV2") and isinstance(stage_obj, tir.ExternalStageV2)
                    else (stage_obj.output,)
                )
                for key, spec in zip(op.outputs, op_outputs, strict=True):
                    known_specs[key] = spec
    for key, spec in zip(call.inputs, stage.inputs[:inputs], strict=True):
        if key in known_specs and known_specs[key] != spec:
            raise ValueError(f"{component}: data input spec mismatch for {key}")
    for key, spec in zip(call.outputs, (v2.outputs if v2 is not None else (stage.output,)), strict=True):
        if key in known_specs and known_specs[key] != spec:
            raise ValueError(f"{component}: data output spec mismatch for {key}")

    if weight_bindings is not None:
        if weights is not None or weight_fields is not None:
            raise ValueError(f"{component}: choose only one of weights, weight_fields or weight_bindings")
        if v2 is None:
            raise ValueError(f"{component}: weight_bindings requires ExternalStageV2")
        layer_binding_cls = getattr(tir, "LayerBinding", ())
        for binding in weight_bindings.values():
            if isinstance(binding, layer_binding_cls):
                if call.layer_index is None:
                    raise ValueError(f"{component}: per-layer weights require an active layer loop")
                if len(binding.rows) != original.capacity:
                    raise ValueError(
                        f"{component}: layer weight row count {len(binding.rows)} "
                        f"disagrees with component capacity {original.capacity}"
                    )
        bindings = dict(weight_bindings)
    else:
        if getattr(stage, "weight_layouts", ()):
            raise ValueError(
                f"{component}: packed weights require an explicit graph with registered layouts or weight_bindings"
            )
        bindings = _replacement_weights(component, original, call, weights, weight_fields)
        if bindings and v2 is None:
            raise ValueError(f"{component}: map every original weight to a V2 argument")
    readonly, buffers = [], []
    if v2 is not None:
        for i, binding in enumerate(_weight_bindings(v2, bindings)):
            readonly.append((tir.NamedPort(f"__tk_{index}_weight_{i}", binding.spec), binding))
        for i, spec in enumerate(v2.inputs[v2.workspace_start :]):
            buffers.append(tir.NamedPort(f"__tk_{index}_workspace_{i}", spec))
    extra = tuple(port.name for port, _ in readonly) + tuple(port.name for port in buffers)
    body = _replace_flow_call(flow.body, call, replace(call, inputs=(*call.inputs, *extra)))
    updated = replace(flow, body=body, readonly=(*flow.readonly, *readonly), buffers=(*flow.buffers, *buffers))
    bound_stage = (
        stage
        if (stage.capacity, stage.steps) == (original.capacity, original.steps)
        else replace(stage, capacity=original.capacity, steps=original.steps)
    )
    following = (*program.following[:index], bound_stage, *program.following[index + 1 :])
    return replace(program, dataflow=updated, following=following)
