"""Advance Qwen4's independent four-token index history on XH2."""

from dataclasses import dataclass
from pathlib import Path

from .....kernel_op import KernelOp
from .....recipe import Kernel
from .....spec import KernelSpec, Port
from ..ports import GROUP, INDEX_HISTORY, completed_keys


def _port(*shape: int) -> Port:
    return Port(shape, "64C", (1,) * (len(shape) - 1) + (64,))


_LENGTH = Port((1,), "64C", (64,), dtype="int32")
_TAIL = _port(1, GROUP, 128)


@dataclass(frozen=True)
class _HistoryOp(KernelOp):
    rows: int = 1

    def __post_init__(self):
        if type(self.rows) is not int or self.rows not in (1, 256):
            raise ValueError("Expected 1 or 256 QSA queries")

    @property
    def name(self):
        return f"qsa_{Path(self.source).stem}_{self.rows}"

    def build(self):
        return Kernel.from_file(
            self.spec(),
            Path(__file__).with_name(self.source),
            defines=(("TK_INDEX_ROWS", str(self.rows)),),
            check_rvv=True,
        )


class IndexPoolOp(_HistoryOp):
    """Return [four-row FP32 mean, group-start cos, sin] rounded to FP16.

    Tail rows 0..2 retain incomplete unnormalized index keys. Row 3 holds
    their first position's cosine and sine. Only old_length % 4 live keys
    are read. Incomplete groups output zeros and are never published. The
    aligned T256 path leaves the same writable tail port untouched.
    """

    source = "pool.cpp"
    writable_inputs = (2,)

    def spec(self):
        inputs = (_port(1, self.rows, 256), _LENGTH, _TAIL)
        output = _port(1, max(1, self.rows // GROUP), 256)
        return KernelSpec(self.name, inputs, output, writable_inputs=self.writable_inputs)


class IndexAppendOp(_HistoryOp):
    """Commit completed post-RoPE index keys, then yield the selector's head-major queries."""

    source = "append.cpp"
    writable_inputs = (3,)

    def spec(self):
        inputs = (_port(1, self.rows, 4, 128), completed_keys(self.rows), _LENGTH, INDEX_HISTORY)
        return KernelSpec(self.name, inputs, _port(1, 4, self.rows, 128), writable_inputs=self.writable_inputs)


class IndexBlockPoolOp(_HistoryOp):
    """Pool all completed groups using the incoming tail and retain the exact last T1 writes."""

    source = "pool_block.cpp"
    writable_inputs = (2,)

    def __post_init__(self):
        if type(self.rows) is not int or self.rows not in (2, 4, 8):
            raise ValueError("Expected 2, 4 or 8 QSA decode rows")

    def spec(self):
        inputs = (_port(self.rows, 1, 256), _LENGTH, _TAIL, _LENGTH)
        output = _port(1, max(1, self.rows // GROUP), 256)
        return KernelSpec(self.name, inputs, output, writable_inputs=self.writable_inputs)
