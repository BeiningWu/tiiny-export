"""Single-token W4 projection in the four-stream Hyper connection."""

from dataclasses import dataclass
from pathlib import Path

from ...kernel_op import KernelPlan, PlannedKernelOp
from ...recipe import Kernel
from ...spec import KernelSpecV2, Port
from ...xh2.config_gen import ConfigHeader
from ...xh2.linear import MACRO_FIELDS, MACROS, MANTISSA_PAGE_BYTES
from ...xh2.lut import TABLE_BYTES, gated_sigmoid_payload, silu_payload, table_blob
from ...xh2.resources import SmAllocation, SmLayout
from ...xh2.weights import WeightLayout


_CSRC = Path(__file__).resolve().parent / "csrc"
_LAYOUTS = (("gate", WeightLayout.linear_w4(8192, 384)), ("up", WeightLayout.linear_w4(256, 8192)))


def _tables() -> tuple[bytes, dict]:
    return table_blob(silu_payload() + gated_sigmoid_payload())


def _sm_layout() -> SmLayout:
    # A gate panel fills four WB macros. The narrower up projection uses only four groups per macro.
    gate_panels = 3 * 2
    up_blocks = 8
    panel_fields = MACROS * MACRO_FIELDS
    regions = []
    for name, size in (
        ("mantissa", gate_panels * MANTISSA_PAGE_BYTES),
        ("gate_fields", gate_panels * panel_fields),
        ("gate_exp", 6144 + 128),
        ("gate_sig", 12288 + 256),
        ("up_pages", up_blocks * 32 * 1024),
        ("up_fields", up_blocks * panel_fields),
        ("up_exp", 4096),
        ("up_sig", 8192),
        ("raw", 2048),
        ("prod", 2048),
        ("input", 1024 + 128),
        ("partial", 384),
        ("tile", 192),
        ("peer", 192),
        ("gates", 256),
        ("mask", 64),
        ("temp", 128),
        ("small", 192),
        ("out", 2048),
    ):
        regions.append(SmAllocation(name, regions[-1].end if regions else 0, size))
    return SmLayout(tuple(regions))


@dataclass(frozen=True)
class HyperProjectionOp(PlannedKernelOp):
    """Apply joined down/gate and up projections to a normalized 8192-channel row.

    The first 256 down outputs feed SiLU, the remaining 128 contain four gate
    logits and padding. Keep the four-stream reduction in the calling graph.
    """

    @property
    def name(self) -> str:
        return "hyper_projection"

    def build_plan(self) -> KernelPlan:
        row = Port((1, 1, 8192), "128C", (1, 1, 128))
        _, header = _tables()
        spec = KernelSpecV2(
            name=self.name,
            inputs=(row,),
            outputs=(row, Port((1, 1, 128), "128C", (1, 1, 128))),
            weights=tuple((name, layout.port) for name, layout in _LAYOUTS),
            weight_layouts=tuple((name, layout.fingerprint) for name, layout in _LAYOUTS),
            lut_header=header,
        )
        constants = [("unsigned", "SigmoidOffset", str(TABLE_BYTES))]
        for name, layout in _LAYOUTS:
            for plane, offset, _ in layout.segments:
                constants.append(("unsigned", f"{name.title()}{plane.title()}Off", str(offset)))
        config = ConfigHeader.from_spec(
            spec,
            filename="hyper_projection_config_gen.h",
            namespace="tiiny::hyper::gen",
            sm=_sm_layout(),
            input_names=("Carrier",),
            output_names=("Output", "Gates"),
            constants=tuple(constants),
        )
        return KernelPlan(spec, config=config, weight_layouts=_LAYOUTS)

    def build(self) -> Kernel:
        lut, _ = _tables()
        return self.from_file(
            _CSRC / "projection.cpp",
            op_kind="hyper",
            lut=lut,
            check_rvv=True,
            rv0_safe=True,
        )
