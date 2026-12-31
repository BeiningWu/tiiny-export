"""Dense Qwen4 grouped-query attention with mutable cache inputs."""

from pathlib import Path

from ....recipe import Kernel
from ....spec import KernelSpec, Port
from .._base import LutAttentionOp
from ..profile import LUT_HEADER, exponent_table


class _CausalOp(LutAttentionOp):
    """Post-RoPE Q (scaled by 1/16), K, V and two immutable int32 length inputs.

    The last three inputs are distinct, private mutable G32E8 K, G32E8 V and FP16 V tail.
    Lengths must remain graph inputs throughout a launch. The result excludes the gate
    and output projection. Only contiguous, fully visible dense history is supported.
    """

    rows: int
    source: str
    capacity = 2048
    writable_inputs = (5, 6, 7)

    def spec(self) -> KernelSpec:
        query = Port((1, 16, self.rows, 256), "128C", (1, 1, 1, 128))
        token = Port((1, 2, self.rows, 256), "128C", (1, 1, 1, 128))
        length = Port((1,), "64C", (64,), dtype="int32")
        cache = (1, 2, self.capacity, 256)
        key = Port(cache, "256C", (1, 1, 1, 256), dtype="int8", axis=3)
        value = Port(cache, "256C", (1, 1, 1, 256), dtype="int8", axis=2)
        tail = Port((1, 2, 64, 256), "128C", (1, 1, 1, 128))
        inputs = (query, token, token, length, length, key, value, tail)
        return KernelSpec(self.name, inputs, query, lut_header=LUT_HEADER, writable_inputs=self.writable_inputs)

    def build(self) -> Kernel:
        return Kernel.from_file(
            self.spec(),
            Path(__file__).with_name(self.source),
            lut=exponent_table(),
            defines=(("TK_CAUSAL_CAPACITY", str(self.capacity)), ("TK_CAUSAL_ROWS", str(self.rows))),
            check_rvv=True,
        )


class CausalDecodeOp(_CausalOp):
    """Append one token to an existing dense prefix of 0–2047 tokens on XH2 ECO2."""

    name = "causal_decode"
    rows = 1
    source = "entry.cpp"


class CausalPrefillOp(_CausalOp):
    """Append 256 tokens to an aligned dense prefix on XH2 ECO2, up to 2048 total.

    Both old_length and new_length must be multiples of 256 and new_length must be 256.
    The causal diagonal includes the current query. No future cache rows are written.
    """

    name = "causal_prefill"
    rows = 256
    source = "prefill.cpp"
