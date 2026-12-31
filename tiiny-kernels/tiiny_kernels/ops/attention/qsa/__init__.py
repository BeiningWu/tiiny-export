"""Qwen4 single-token QSA with an explicit completed-group selection."""

from dataclasses import replace
from pathlib import Path

from ....recipe import Kernel
from ....spec import KernelSpec
from ..causal import CausalDecodeOp
from ..profile import exponent_table
from .ports import CAPACITY, group_mask


class QsaDecodeOp(CausalDecodeOp):
    """Append one token and attend the selected prefix on XH2 ECO2.

    The first eight ports match CausalDecodeOp with 8192-token K/V capacity.
    Input 8 is a binary int8 group mask. It selects min(512, length // 4)
    complete groups of four causal tokens, plus the current partial group.
    The device includes that partial group independently of the complete quota.
    """

    name = "qsa_decode"
    capacity = CAPACITY

    def spec(self) -> KernelSpec:
        spec = super().spec()
        return replace(spec, inputs=(*spec.inputs, group_mask(self.rows)))

    def build(self) -> Kernel:
        return Kernel.from_file(
            self.spec(),
            Path(__file__).with_name("entry.cpp"),
            lut=exponent_table(),
            defines=(("TK_CAUSAL_CAPACITY", str(self.capacity)),),
            include_dirs=(Path(__file__).resolve().parent.parent / "causal",),
            check_rvv=True,
        )
