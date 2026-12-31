"""Advance one Qwen4 causal sequence while sharing its index and immutable KV pages."""

from dataclasses import dataclass, replace
from pathlib import Path

from .....kernel_op import KernelOp
from .....recipe import Kernel
from .....spec import KernelSpec, Port
from ...profile import exponent_table
from .. import QsaDecodeOp
from ..ports import CAPACITY, INDEX_HISTORY, cache_words, completed_keys


@dataclass(frozen=True)
class QsaBlockOp(KernelOp):
    """Advance one contiguous, fully populated block at any prefix within 8192 tokens.

    Q, K, V and the four index queries are token-major. The caller supplies the
    normalized and rotated keys for groups completed here, in order. T1 and T2
    pass one ignored placeholder when no group completes.
    K/V retain their G32E8 order under an optional int32 carrier for loop views.
    """

    rows: int
    opaque_cache: bool = False
    writable_inputs = (*QsaDecodeOp.writable_inputs, 10)

    def __post_init__(self):
        if type(self.rows) is not int or self.rows not in (1, 2, 4, 8):
            raise ValueError("Expected 1, 2, 4 or 8 QSA decode rows")

        if type(self.opaque_cache) is not bool:
            raise ValueError("opaque_cache must be a boolean")

    @property
    def name(self):
        suffix = "_words" if self.opaque_cache else ""
        return f"qsa_block_{self.rows}{suffix}"

    def spec(self) -> KernelSpec:
        base = QsaDecodeOp().spec()
        if self.opaque_cache:
            base = cache_words(base)

        def batch(port):
            return replace(port, shape=(self.rows, *port.shape[1:]))

        query, key, value = map(batch, base.inputs[:3])
        iq = Port((self.rows, 1, 4, 128), "64C", (1, 1, 1, 64))
        inputs = (query, key, value, *base.inputs[3:8], iq, completed_keys(self.rows), INDEX_HISTORY)
        return replace(base, name=self.name, inputs=inputs, output=query, writable_inputs=self.writable_inputs)

    def build(self) -> Kernel:
        parent = Path(__file__).resolve().parent
        return Kernel.from_file(
            self.spec(),
            parent / "entry.cpp",
            lut=exponent_table(),
            defines=(("TK_CAUSAL_CAPACITY", str(CAPACITY)), ("TK_BLOCK_ROWS", str(self.rows))),
            include_dirs=(parent.parent, parent.parent.parent / "causal", parent.parent / "select"),
            check_rvv=True,
        )
