"""Standalone gated readout for the prefill state scan."""

from dataclasses import dataclass

from ...kernel_op import KernelPlan, PlannedKernelOp
from ...recipe import Kernel
from ...spec import KernelSpecV2, Port
from ...xh2.config_gen import ConfigHeader
from ...xh2.lut import gated_sigmoid_payload, table_blob
from .common import CSRC
from .layout import HEADS, OUTPUT_ROWS, TOKENS, WIDTH, output_layout


@dataclass(frozen=True)
class GatedDeltaOutputOp(PlannedKernelOp):
    """Normalize each 128-channel prefill head, apply its weight, then multiply by sigmoid(z).

    Takes FP16 core and z in [256, 32 * 128] token-major order, plus one shared FP16
    [128] weight. The output has the core shape. Uses epsilon 1e-6 and the Qwen4 GDN LUT.
    vp_norm batches scaled FP16 inverse roots on four VPs. Tiles that exceed the
    FP16 accumulator output range recompute their factors with the FP32 path.
    """

    vp_norm: bool = False

    @property
    def name(self) -> str:
        return "gdr_output"

    def build_plan(self) -> KernelPlan:
        if type(self.vp_norm) is not bool:
            raise TypeError("vp_norm must be a boolean")
        data = Port((TOKENS, HEADS * WIDTH), "128C", (1, 128))
        weight = Port((WIDTH,), "128C", (128,))
        _, header = table_blob(gated_sigmoid_payload())
        spec = KernelSpecV2(name=self.name, inputs=(data, data, weight), outputs=(data,), lut_header=header)
        config = ConfigHeader.from_spec(
            spec,
            filename="gdr_output_config_gen.h",
            namespace="tiiny::gdr::gen",
            input_names=("Core", "Gate", "Weight"),
            constants=(
                ("unsigned", "Rows", f"{OUTPUT_ROWS}u"),
                ("unsigned", "Width", f"{WIDTH}u"),
                ("bool", "VpNorm", str(self.vp_norm).lower()),
            ),
            sm=output_layout(),
        )
        return KernelPlan(spec, config=config, variant="vp_rms" if self.vp_norm else "batched_rms")

    def build(self) -> Kernel:
        return self.from_file(
            CSRC / "gdr_output.cpp",
            lut=table_blob(gated_sigmoid_payload())[0],
            op_kind="recurrent",
            check_rvv=True,
            rv0_safe=False,
        )
