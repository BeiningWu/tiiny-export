"""Map row expressions to graph ports and the input banks used by tiiny/row.h."""

from dataclasses import dataclass

from ..spec import Port
from .frontend import Program
from .shapes import RowValue, Shape, infer_rows


@dataclass(frozen=True)
class RowLayout:
    """Keep the DSL parameter order separate from the data-first device ABI."""

    inputs: tuple[Port, ...]
    weights: tuple[tuple[str, Port], ...]
    outputs: tuple[Port, ...]
    values: dict[int, RowValue]
    slots: dict[int, int]
    broadcast_mask: int
    row_scalar_mask: int

    @property
    def scalar_inputs(self) -> set[int]:
        """Input indices in the program, before the data and weight slots are reordered."""
        return {i for i in self.slots if self.values[i].scalar}


def _port(shape: Shape) -> Port:
    block = 128 if shape[-1] == 1 or shape[-1] % 128 == 0 else 64
    return Port(shape, f"{block}C", (1,) * (len(shape) - 1) + (block,))


def plan_row_layout(program: Program, shape: Shape, input_shapes: dict[str, Shape] | None) -> RowLayout:
    """Validate broadcast axes and assign read-only norm weights after the data inputs."""
    _, rows, width = shape
    arity = len(program.names)
    norm_weights = set()
    for i in program.live():
        node = program.nodes[i]
        if node.op in ("rms_norm", "layer_norm"):
            norm_weights.update(arg for arg in node.args[1:] if arg < arity)

    if input_shapes is None:
        shapes = [(width,) if i in norm_weights else shape for i in range(arity)]
    else:
        shapes = [input_shapes[name] for name in program.names]

    data = []
    weights = []
    for i, dims in enumerate(shapes):
        if dims == (width,) and i in norm_weights:
            if width % 128:
                raise ValueError("read-only FP16 scale and bias require 128C alignment")
            weights.append(i)
        elif dims in (shape, (1, 1, width), (width,), (1, rows, 1)):
            data.append(i)
        else:
            raise ValueError(
                f"incompatible shape {dims} for {program.names[i]!r}; expected "
                f"(1, {rows}, {width}), (1, 1, {width}), ({width},) or (1, {rows}, 1)"
            )

    if len(data) > 4:
        raise ValueError("row kernels support at most 4 data inputs")
    if arity > 6:
        raise ValueError("row kernels support at most 6 total operands")

    slots = {index: slot for slot, index in enumerate((*data, *weights))}
    broadcast_mask = 0
    row_scalar_mask = 0
    for index, slot in slots.items():
        dims = shapes[index]
        if dims == shape:
            continue
        if dims == (1, rows, 1):
            row_scalar_mask |= 1 << slot
        else:
            broadcast_mask |= 1 << slot

    values = infer_rows(program, shapes, width)
    return RowLayout(
        inputs=tuple(_port(shapes[i]) for i in data),
        weights=tuple((program.names[i], _port(shapes[i])) for i in weights),
        outputs=tuple(_port(values[i].shape) for i in program.results),
        values=values,
        slots=slots,
        broadcast_mask=broadcast_mask,
        row_scalar_mask=row_scalar_mask,
    )
