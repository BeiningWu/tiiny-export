"""Qwen4 grouped-query sparse prefill on the original physical KV pages."""

from dataclasses import replace
from pathlib import Path

from .....recipe import Kernel
from .....spec import KernelSpec
from ...causal import CausalPrefillOp
from ...profile import exponent_table
from ..ports import CAPACITY, group_mask


class QsaPrefillOp(CausalPrefillOp):
    """Append one aligned block of 256 tokens and attend up to 8192 tokens on XH2 ECO2.

    Input 8 contains one int8 selection flag per query and group of four tokens,
    including the current partial group. The original K/V order and quantization
    groups are preserved. old_length must be a multiple of 256 and new_length is 256.
    """

    name = "qsa_prefill"
    capacity = CAPACITY
    source = "entry.cpp"

    def spec(self) -> KernelSpec:
        spec = super().spec()
        return replace(spec, inputs=(*spec.inputs, group_mask(self.rows)))

    def build(self) -> Kernel:
        return Kernel.from_file(
            self.spec(),
            Path(__file__).with_name(self.source),
            lut=exponent_table(),
            defines=(
                ("TK_CAUSAL_CAPACITY", str(CausalPrefillOp.capacity)),
                ("TK_CAUSAL_ROWS", str(self.rows)),
                ("TK_QSA_CAPACITY", str(self.capacity)),
            ),
            include_dirs=(Path(__file__).resolve().parent.parent.parent / "causal",),
            check_rvv=True,
        )
