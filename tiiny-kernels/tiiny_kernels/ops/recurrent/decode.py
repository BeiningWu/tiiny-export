"""Single-token recurrent state update and readout."""

from dataclasses import dataclass

from ...kernel_op import KernelPlan, PlannedKernelOp
from ...recipe import Kernel
from ...spec import KernelSpecV2
from ...xh2.config_gen import ConfigHeader
from ...xh2.lut import table_blob
from .common import CSRC, STATE, STEP_NAMES, exp_payload, step_ports
from .layout import decode_layout


@dataclass(frozen=True)
class GatedDeltaDecodeOp(PlannedKernelOp):
    """Update 32 independent 128×128 FP16 states, then read each with its query.

    Inputs are L2-normalized query and key (query already scaled by 1/√128),
    value, log decay, sigmoid beta and previous state. Returns (next_state, readout).
    With paired_qk=True supply 16 query and key heads. Each consecutive pair of value heads
    shares one of them. The default accepts 32 independent query and key heads.
    Batch and sequence length are both one. Masking and cache writes belong to the caller.
    """

    paired_qk: bool = False

    @property
    def name(self) -> str:
        return "gdr_decode"

    def build_plan(self) -> KernelPlan:
        if type(self.paired_qk) is not bool:
            raise ValueError("paired_qk must be a boolean")
        qk, data, scalar = step_ports(1, paired=self.paired_qk)
        _, header = table_blob(exp_payload())
        spec = KernelSpecV2(
            name=self.name, inputs=(qk, qk, data, scalar, scalar, STATE), outputs=(STATE, data), lut_header=header
        )
        config = ConfigHeader.from_spec(
            spec,
            filename="gdr_decode_config_gen.h",
            namespace="tiiny::gdr::gen",
            input_names=STEP_NAMES,
            output_names=("NextState", "Readout"),
            constants=(
                ("unsigned", "Steps", "1u"),
                ("bool", "PairedQk", str(self.paired_qk).lower()),
            ),
            sm=decode_layout(self.paired_qk),
        )
        return KernelPlan(spec, config=config, variant="vp4_paired" if self.paired_qk else "vp4")

    def build(self) -> Kernel:
        return self.from_file(
            CSRC / "gdr_decode.cpp",
            lut=table_blob(exp_payload())[0],
            op_kind="recurrent",
            rv0_safe=True,
        )
