"""Build fixed-length, row-by-row device loops on an existing Tiiny IR graph."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from math import prod
from typing import TYPE_CHECKING

from .craft import _iter_flow_calls, _writable_names


if TYPE_CHECKING:
    import tiiny_ir as tir

    _Handles = tuple[tir.TensorHandle, ...]


def _check_buffers(flow: tir.Dataflow, names: set[str]) -> None:
    """Prove one complete write per scan input using the graph recorded so far."""
    dense = {port.name for port in flow.buffers} - set(flow.native_buffers)
    if names - dense:
        raise ValueError("scan inputs must be graph inputs or dense workspace buffers")
    views = {view.tensor.name: view for view in flow.views if view.source.name in names}
    written = set()
    for op in flow.body:
        for call in _iter_flow_calls((op,)):
            for name in call.inputs:
                root = views[name].source.name if name in views else name
                if root in names and root not in written:
                    raise ValueError(f"scan buffer {root} was read before initialization")
            for name in call.outputs:
                if name not in views:
                    continue
                view = views[name]
                root = view.source.name
                if root in written:
                    raise ValueError(f"scan buffer {root} has multiple writers")
                if call is op:
                    full = view.offset == 0 and prod(view.tensor.spec.shape) == prod(view.source.spec.shape)
                else:
                    full = (
                        call in op.calls
                        and op.length is None
                        and op.start == 0
                        and view.index == op.index
                        and view.axis == 0
                        and view.axis_step == view.tensor.spec.shape[0] == 1
                        and view.count == view.source.spec.shape[0]
                    )
                if not full:
                    raise ValueError(f"scan buffer {root} needs an unconditional full write or a complete row loop")
                written.add(root)
    if names - written:
        raise ValueError(f"uninitialized scan buffers {sorted(names - written)}")


def _check_step(program: tir.Program, rows: _Handles, state: _Handles, outputs: _Handles) -> None:
    import tiiny_ir as tir

    flow = program.dataflow
    source = {view.tensor.name: view.source.name for view in flow.views}
    row_names = {value.name for value in rows}
    sequences = {source[name] for name in row_names}
    history = {value.name for value in outputs}
    state_names = {value.name for value in state}
    unread = row_names | state_names
    pending = history | state_names
    protected = {value.name for value in flow.arguments} | history
    for call in flow.body[-1].calls:
        if not isinstance(call, tir.FlowCall):
            raise ValueError("scan requires an unconditional sequence of calls")
        if _writable_names(program, call):
            raise ValueError("scan cannot track writable_inputs. Use explicit state outputs or a graph loop")
        for name in call.inputs:
            root = source.get(name, name)
            if root in sequences and name not in row_names:
                raise ValueError(f"scan must read {root} through the current row")
            if name in history and name in pending:
                raise ValueError(f"scan output {root} was read before it was written")
            unread.discard(name)
            unread.discard(root)
        for name in call.outputs:
            if name in unread:
                raise ValueError(f"scan state {name} must be read before it is updated")
            if source.get(name) in sequences or (name in protected and name not in pending):
                raise ValueError(f"unexpected or repeated scan write to {source.get(name, name)}")
            pending.discard(name)
    if pending:
        missing = sorted(source.get(name, name) for name in pending)
        raise ValueError(f"scan must write each output and state once, missing {missing}")
    if unread:
        raise ValueError(f"unused scan rows {sorted(source[name] for name in unread)}")


def scan(
    graph: tir.GraphBuilder,
    step: Callable[[_Handles, _Handles, _Handles], object],
    *,
    inputs: Sequence[tir.TensorHandle],
    outputs: Mapping[str, tir.TensorSpec],
    state: Sequence[tir.TensorHandle] = (),
) -> _Handles:
    """Append one device loop over dense FP16 inputs or fully written graph buffers.

    The builder invokes ``step(rows, state, destinations)`` once to record the body.
    Use ``outputs=`` on the stage calls to write each destination and update each
    state. A state handle names a loop-carried result. Kernels must preserve their
    input buffers. Bind external weights and private workspace before scan.

    Each output spec describes one step, with leading dimension one. Return the
    complete histories in mapping order followed by final states in input order.
    """
    import tiiny_ir as tir

    inputs, state = tuple(inputs), tuple(state)
    if not inputs or not (outputs or state):
        raise ValueError("scan requires sequence inputs and at least one output or state")
    args = (*inputs, *state)
    if any(not any(value is arg for arg in graph.inputs) for value in state):
        raise ValueError("scan state must use direct inputs of this graph")
    if any(not isinstance(arg, tir.TensorHandle) or arg.owner is not graph or arg.spec is None for arg in inputs):
        raise ValueError("scan requires statically typed inputs of this graph")
    if len({arg.name for arg in args}) != len(args):
        raise ValueError("scan inputs and state must be distinct")
    if any(not isinstance(spec, tir.TensorSpec) or spec.shape[0] != 1 for spec in outputs.values()):
        raise ValueError("scan output specs must have leading dimension one")
    for spec in (*(arg.spec for arg in args), *outputs.values()):
        if spec.dtype != "float16" or spec.packing is not None:
            raise ValueError("scan requires dense FP16 tensors")
    steps = inputs[0].spec.shape[0]
    if any(value.spec.shape[0] != steps for value in inputs):
        raise ValueError("scan inputs must have the same number of steps")
    buffers = {value.name for value in inputs} - {value.name for value in graph.inputs}
    if buffers:
        _check_buffers(graph.build(graph.inputs).dataflow, buffers)

    history = tuple(graph.buffer(tir.TensorSpec((steps, *spec.shape[1:])), name=name) for name, spec in outputs.items())
    with graph.loop(steps) as index:

        def row(value: tir.TensorHandle) -> tir.TensorHandle:
            return graph.view(value, (1, *value.spec.shape[1:]), axis=0, index=index)

        rows = tuple(map(row, inputs))
        destinations = tuple(map(row, history))
        step(rows, state, destinations)

    result = (*history, *state)
    # Inspect the public IR snapshot before compilation, while the builder can still accept more stages.
    _check_step(graph.build(result), rows, state, destinations)
    return result
