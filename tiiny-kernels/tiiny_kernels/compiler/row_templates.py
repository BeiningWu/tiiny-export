"""C++ templates for last-axis reductions, broadcast expressions and fused row operations."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import TYPE_CHECKING

from ..spec import Port
from . import cpp
from .frontend import Program
from .row_layout import RowLayout
from .tables import TABLE_OPS


if TYPE_CHECKING:
    from .rows import RowPlan


_SCALAR_OPS = {
    "add": "{} + {}",
    "sub": "{} - {}",
    "mul": "{} * {}",
    "div": "{} / {}",
    "maximum": "__builtin_fmaxf({}, {})",
    "minimum": "__builtin_fminf({}, {})",
    "abs": "__builtin_fabsf({})",
    "sqrt": "__builtin_sqrtf({})",
    "rsqrt": "tiiny::row::inverse_root({})",
}
_WORK_SRC = "6 * tiiny::bank_bytes"
_WORK_DST = "7 * tiiny::bank_bytes"
_DOT_SCRATCH = "8 * tiiny::bank_bytes"
_OUT_BANK_BASE = 9


def _vectors(program: Program, layout: RowLayout, outputs: Sequence[int], available: Collection[int] = ()) -> cpp.Block:
    return cpp.vectors(
        program, outputs, load_inputs=True, available=available, slot_map=layout.slots, row_scalars=layout.scalar_inputs
    )


def _reduce(program: Program, layout: RowLayout, index: int, width: int) -> cpp.Block:
    expr = program.nodes[index]
    if expr.op == "dot":
        left, right = (layout.slots[i] for i in expr.args)
        args = f"{width}, {left} * tiiny::bank_bytes, {right} * tiiny::bank_bytes, {_DOT_SCRATCH}"
        return cpp.statement(f"const float scalar = tiiny::row::dot<{args}>(ctx);", node=index)

    (src,) = expr.args
    kind = {"sum": "Sum", "mean": "Mean", "max": "Maximum"}[expr.op]
    return cpp.template(
        """
        const float scalar = tiiny::row::reduce<$width, tiiny::row::Reduction::$kind>([&](size_t offset) {
            $compute
            $result
        });
        """,
        width=layout.values[src].shape[-1],
        kind=kind,
        compute=_vectors(program, layout, (src,)),
        result=cpp.statement(f"return v{src};", node=index),
    )


def _row_scalars(program: Program, layout: RowLayout, reduction: int) -> tuple[cpp.Block, set[int]]:
    # Sums and dot products can exceed FP16 even when the scaled result fits.
    # Keep row-only math in FP32 up to the first vector use or final store.
    values = {reduction: "scalar"}
    scalars = []
    broadcasts = set()
    for i in program.live(stop=(reduction,)):
        expr = program.nodes[i]
        if expr.op == "input" and layout.values[i].scalar:
            values[i] = f"tiiny::vec::lane(tiiny::vec::read({layout.slots[i]} * tiiny::bank_bytes), 0)"
        elif expr.op == "splat":
            values[i] = f"{expr.value}f"
        elif expr.op in _SCALAR_OPS and layout.values[i].scalar and all(j in values for j in expr.args):
            value = _SCALAR_OPS[expr.op].format(*(values[j] for j in expr.args))
            if layout.values[i].dtype == "float16":
                value = f"static_cast<float16_t>({value})"
            scalars.append((f"const float s{i} = {value};", i))
            values[i] = f"s{i}"
        else:
            broadcasts.update(j for j in expr.args if j in values)
    broadcasts.update(i for i in program.results if i in values)
    if scalars:
        scalars.append(("", None))
    splats = tuple((f"const tiiny::vec::Half v{i} = tiiny::vec::splat({values[i]});", i) for i in sorted(broadcasts))
    return tuple(scalars) + splats, broadcasts


def _stage_row(program: Program, layout: RowLayout, index: int, width: int) -> cpp.Block:
    """Write the operand to scratch before invoking the row primitive."""
    expr = program.nodes[index]
    if expr.op == "softmax" and layout.values[index].scalar:
        return ()

    src = expr.args[0]
    fill = cpp.fill_bank(width * 2, _WORK_SRC, _vectors(program, layout, (src,)), src)
    if expr.op in TABLE_OPS:
        apply = f"tiiny::nl::apply(ctx, {_WORK_SRC}, {width * 2});"
    elif expr.op == "softmax":
        apply = f"tiiny::row::softmax_bank<{width}, {_WORK_SRC}, {_WORK_DST}>(ctx);"
    else:
        center = "true" if expr.op == "layer_norm" else "false"
        args = f"{width}, {center}, {_WORK_SRC}, {_WORK_DST}, {_DOT_SCRATCH}"
        apply = f"tiiny::row::normalize_bank<{args}>(ctx, {expr.value}f);"
    return fill + cpp.statement(apply)


def _load_row(program: Program, layout: RowLayout, index: int) -> tuple[cpp.Block, set[int]]:
    """Load the staged value and keep shared scale and bias expressions available to the epilogue."""
    expr = program.nodes[index]
    available = {index}
    params = ()
    bank = _WORK_SRC if expr.op in TABLE_OPS else _WORK_DST
    value = f"tiiny::vec::read({bank} + offset)"
    if expr.op == "softmax" and layout.values[index].scalar:
        value = "tiiny::vec::splat(1.0f)"
    elif expr.op in ("rms_norm", "layer_norm"):
        weights = expr.args[1:]
        params = _vectors(program, layout, weights)
        available.update(program.live(weights))
        value = f"tiiny::vec::mul({value}, v{weights[0]})"
        if expr.op == "layer_norm":
            value = f"tiiny::vec::add({value}, v{weights[1]})"
    return params + cpp.statement(f"const tiiny::vec::Half v{index} = {value};", node=index), available


def _write_result(output: int, result: int, scalar: bool) -> cpp.Block:
    bank = _OUT_BANK_BASE + output
    if not scalar:
        return cpp.statement(f"tiiny::vec::write({bank} * tiiny::bank_bytes + offset, v{result});")
    return cpp.template(
        """
        if (offset == 0) {
            for (size_t lane_offset = 0; lane_offset < 256; lane_offset += 64) {
                tiiny::vec::write($bank * tiiny::bank_bytes + lane_offset, v$result);
            }
        }
        """,
        bank=bank,
        result=result,
    )


def _store(output: int, port: Port) -> cpp.Block:
    address = f"{_OUT_BANK_BASE + output} * tiiny::bank_bytes"
    stride = 2 * max(port.shape[-1], port.block[-1])
    store = cpp.statement(
        f"tiiny::dma::store_blocking(ctx, TIINY_OUTPUT_SLOT + {output}, row * {stride}, {address}, {stride}, "
        "tiiny::signals::kStoreDone);"
    )
    # A channel result has one writer even when other outputs cover many rows.
    if len(port.shape) == 1 or port.shape[1] == 1:
        return cpp.template(
            """
            if (row == 0) {
                $store
            }
            """,
            store=store,
        )
    return store


def _standalone(program: Program, plan: RowPlan) -> cpp.KernelSource:
    _, rows, width = plan.shape
    (node,) = program.results
    expr = program.nodes[node]
    if expr.op == "softmax":
        call = f"tiiny::row::softmax<{rows}, {width}>(ctx);"
    else:
        schedule = plan.schedule
        batch_arg = f", {schedule.batch}" if schedule.batch else ", 1" if schedule.force_rvv else ""
        center = "true" if expr.op == "layer_norm" else "false"
        args = f"{rows}, {width}, false, {center}{batch_arg}"
        call = f"tiiny::row::normalize<{args}>(ctx, {expr.value}f);"
    return cpp.KernelSource("row.h", cpp.statement(call, node=node))


def render(program: Program, plan: RowPlan) -> cpp.KernelSource:
    """Render an existing row plan. All shape, weight and schedule decisions have already been made."""
    layout = plan.layout
    if layout is None:
        return _standalone(program, plan)

    _, rows, width = plan.shape
    prepare = load = ()
    available: set[int] = set()
    staged = plan.norm if plan.norm is not None else plan.lookup
    if plan.reduction is not None:
        reduction = _reduce(program, layout, plan.reduction, width)
        scalars, available = _row_scalars(program, layout, plan.reduction)
        prepare = reduction + cpp.statement("") + scalars
    elif staged is not None:
        prepare = _stage_row(program, layout, staged, width)
        load, available = _load_row(program, layout, staged)

    span = 64 if all(layout.values[i].scalar for i in program.results) else width * 2
    compute = _vectors(program, layout, program.results, available)
    writes = []
    stores = []
    for output, result in enumerate(program.results):
        writes.extend(_write_result(output, result, layout.values[result].scalar))
        stores.extend(_store(output, layout.outputs[output]))

    body = cpp.template(
        """
        tiiny::row::for_each_layout<$rows, $width, $inputs, $broadcast, $scalars, $table>(ctx, [&](size_t row) {
            $prepare
            $evaluate
            $stores
        });
        """,
        rows=rows,
        width=width,
        inputs=len(layout.slots),
        broadcast=f"{layout.broadcast_mask}u",
        scalars=f"{layout.row_scalar_mask}u",
        table="true" if plan.lut is not None else "false",
        prepare=prepare,
        evaluate=cpp.vector_loop(span, load + compute + tuple(writes)),
        stores=tuple(stores),
    )
    return cpp.KernelSource("row.h", body)
