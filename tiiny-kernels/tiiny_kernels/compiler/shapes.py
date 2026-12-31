"""Static shape normalization, broadcasting and precision inference."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import zip_longest

from .frontend import REDUCTIONS, Program


Shape = tuple[int, ...]
ShapeSpec = Sequence[int] | Mapping[str, Sequence[int]]
NormalizedShape = Shape | tuple[tuple[str, Shape], ...]
ResolvedShape = Shape | dict[str, Shape]


def normalize_shape(shape: ShapeSpec, names: tuple[str, ...]) -> NormalizedShape:
    """Freeze the dimensions in parameter order for hashable specializations."""
    if isinstance(shape, Mapping):
        if set(shape) != set(names):
            raise ValueError(f"shape mapping must specify exactly {list(names)}, got {list(shape)}")
        entries: list[tuple[str, tuple[int, ...]]] = []
        for name in names:
            dims = tuple(shape[name])
            if not dims or any(type(n) is not int or n <= 0 for n in dims):
                raise ValueError(f"shape for {name!r} must contain positive integers, got {dims!r}")
            entries.append((name, dims))
        return tuple(entries)
    return tuple(shape)


def unpack_shape(shape: NormalizedShape) -> ResolvedShape:
    """Recover named shapes for lowering and diagnostics."""
    if shape and isinstance(shape[0], tuple):
        return dict(shape)
    return shape


def check_primary_shape(shape: tuple[int, ...]) -> None:
    if len(shape) != 3 or any(type(n) is not int or n <= 0 for n in shape) or shape[0] != 1 or shape[2] % 64:
        raise ValueError("expected [1, rows, width] with positive rows and 64-aligned width")
    if shape[1] * shape[2] >= 1 << 31:
        raise ValueError("tensor exceeds the single-buffer address range")


def primary_shape(inputs: dict[str, Shape]) -> Shape:
    """Resolve the common row and channel axes before validating each broadcast."""
    rows = [s[1] for s in inputs.values() if len(s) == 3 and s[0] == 1]
    if not rows:
        raise ValueError("expected at least one [1, rows, width] input tensor")
    shape = (1, max(rows), max(s[-1] for s in inputs.values()))
    check_primary_shape(shape)
    return shape


@dataclass(frozen=True)
class RowValue:
    shape: tuple[int, ...]
    dtype: str = "float16"

    @property
    def scalar(self) -> bool:
        return bool(self.shape) and self.shape[-1] == 1


def _broadcast(shapes: list[Shape]) -> Shape:
    dims = []
    for axis in zip_longest(*(reversed(s) for s in shapes), fillvalue=1):
        size = max(axis)
        if any(n not in (1, size) for n in axis):
            raise ValueError(f"incompatible broadcast shapes {shapes}")
        dims.append(size)
    return tuple(reversed(dims))


def infer_rows(program: Program, inputs: list[tuple[int, ...]], width: int) -> dict[int, RowValue]:
    """Compute last-axis operations on their own operands before broadcasting their results."""
    values = {i: RowValue(s) for i, s in enumerate(inputs)}
    for i in program.live():
        node = program.nodes[i]
        if node.op == "input":
            continue
        args = [values[j] for j in node.args]
        shapes = [arg.shape for arg in args]
        where = f"{node.op} at line {node.line}"
        if node.op == "splat":
            values[i] = RowValue(())
        elif node.op in REDUCTIONS or node.op == "softmax":
            if not shapes[0]:
                raise ValueError(f"{where} requires a tensor operand")
            if node.op == "softmax":
                values[i] = RowValue(shapes[0])
            else:
                if node.op == "dot" and shapes[0] != shapes[1]:
                    raise ValueError(f"{where} requires equal shapes, got {shapes}")
                dtype = "float16" if node.op == "max" else "float32"
                values[i] = RowValue((*shapes[0][:-1], 1), dtype)
        else:
            if node.op in ("rms_norm", "layer_norm") and (not shapes[0] or shapes[0][-1] != width):
                raise ValueError(f"{where} requires a normalization input of width {width}, got {shapes[0]}")
            try:
                shape = _broadcast(shapes)
            except ValueError as exc:
                raise ValueError(f"{where} has {exc}") from exc
            # XH2 keeps reductions in FP32 until vector use or final writeback.
            fp32 = shape and shape[-1] == 1 and any(arg.dtype == "float32" for arg in args)
            values[i] = RowValue(shape, "float32" if fp32 else "float16")
    return values
