"""One-token GDN between the joint QKVZAB projection and the output projection."""

import math
from dataclasses import dataclass
from functools import cache

from ...kernel_op import KernelPlan, PlannedKernelOp
from ...recipe import Kernel
from ...spec import KernelSpecV2, Port
from ...xh2.config_gen import ConfigHeader
from ...xh2.lut import TABLE_BYTES, gated_sigmoid_payload, interpolation_payload, silu_payload, table_blob
from ...xh2.resources import SmAllocation, SmLayout
from .common import CONV_HISTORY, CSRC, STATE, exp_payload
from .layout import WIDTH, decode_layout


_SOFTPLUS_CUTS = (
    -65504.0,
    -19.5625,
    -10.4453125,
    -7.62890625,
    -6.31640625,
    -4.58984375,
    -2.8828125,
    -1.0712890625,
    0.921875,
    5.5234375,
    65504.0,
)


@cache
def softplus_payload() -> bytes:
    """Same FP16 interpolation knots as the unfused decoder."""
    return interpolation_payload(_SOFTPLUS_CUTS, lambda x: max(0, x) + math.log1p(math.exp(-abs(x))))


def _tables():
    return table_blob(exp_payload() + gated_sigmoid_payload() + silu_payload() + softplus_payload())


def _layout() -> SmLayout:
    bank = 64 * 1024
    tile = 8192 // 8 * 2
    # The NL writes the four Q/K heads immediately before the four V heads.
    # The normalized Q/K destination and all recurrence scratch come from the paired plan.
    return SmLayout(
        (
            *decode_layout(True).regions,
            SmAllocation("activated_qk", 2 * bank - tile // 2, tile // 2),
            SmAllocation("z", 20 * bank, tile // 2),
            SmAllocation("norm", 21 * bank, WIDTH * 2),
            SmAllocation("sum", 22 * bank, 4 * 64),
            SmAllocation("filter", 23 * bank, 4 * tile),
            SmAllocation("stream", 24 * bank, 4 * tile),
            SmAllocation("tap", 25 * bank, tile),
            SmAllocation("mixed", 26 * bank, tile),
            SmAllocation("qk_sum", 27 * bank, 4 * 64),
            SmAllocation("rate", 28 * bank, 64),
            SmAllocation("bias", 29 * bank, 64),
            SmAllocation("ab", 30 * bank, 128),
        )
    )


@dataclass(frozen=True)
class GatedDeltaThinOp(PlannedKernelOp):
    """Consume [QKV, Z, A, B], update FP16 state and conv history, return gated FP16 readout.

    Each of the 32 heads uses a 128-channel norm vector. The first 32 values of the
    rate and bias ports contain -exp(A_log) and dt_bias. The remainder is padding.
    """

    @property
    def name(self) -> str:
        return "gdr_thin"

    def build_plan(self) -> KernelPlan:
        vector = Port((WIDTH,), "128C", (128,))
        spec = KernelSpecV2(
            name=self.name,
            inputs=(Port((1, 1, 8192 + 4096 + 64), "128C", (1, 1, 128)), STATE, CONV_HISTORY),
            weights=(("conv", Port((4, 8192), "128C", (1, 128))), ("norm", vector), ("rate", vector), ("bias", vector)),
            outputs=(Port((1, 1, 4096), "128C", (1, 1, 128)),),
            writable_inputs=(1, 2),
            lut_header=_tables()[1],
        )
        config = ConfigHeader.from_spec(
            spec,
            filename="gdr_thin_config_gen.h",
            namespace="tiiny::gdr::gen",
            input_names=("Projected", "State", "History"),
            sm=_layout(),
            constants=(
                ("unsigned", "Steps", "1u"),
                ("bool", "PairedQk", "true"),
                ("unsigned", "TableBytes", f"{TABLE_BYTES}u"),
            ),
        )
        return KernelPlan(spec, config=config, variant="vp4_paired_gated")

    def build(self) -> Kernel:
        return self.from_file(
            CSRC / "gdr_thin.cpp",
            lut=_tables()[0],
            op_kind="recurrent",
            rv0_safe=True,
        )
