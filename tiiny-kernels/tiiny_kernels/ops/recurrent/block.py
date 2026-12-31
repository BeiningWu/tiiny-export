"""Short Qwen4 blocks that keep the recurrent state on chip between tokens."""

from dataclasses import dataclass

from ...kernel_op import KernelPlan, PlannedKernelOp
from ...recipe import Kernel
from ...spec import KernelSpecV2
from ...xh2.config_gen import ConfigHeader
from ...xh2.lut import table_blob
from .common import CONV_HISTORY, CSRC, STATE, STEP_NAMES, exp_payload, step_ports
from .layout import HISTORY_BYTES, decode_layout


@dataclass(frozen=True)
class GatedDeltaBlockOp(PlannedKernelOp):
    """Run paired GDR updates, returning final state and all readouts by default.

    Q, K, V are token-major. Decay logits and sigmoid beta are flattened token-major
    FP16 vectors, one 64-byte line per token. Each tile owns four consecutive heads.
    With inplace=True the two extra inputs are the producer's next convolution
    history and its mutable destination. Update input 5 (recurrent) and 7 (conv)
    and return only the readouts. Supply disjoint, contiguous cache slices.
    One-token calls use the paired decode layout including its padded gates.
    """

    rows: int
    inplace: bool = False

    @property
    def name(self) -> str:
        return f"gdr_update_{self.rows}" if self.inplace else f"gdr_block_{self.rows}"

    def build_plan(self) -> KernelPlan:
        if type(self.inplace) is not bool:
            raise ValueError("inplace must be a boolean")
        allowed = (1, 2, 4, 8) if self.inplace else (2, 4, 8)
        if type(self.rows) is not int or self.rows not in allowed:
            raise ValueError("GDR block expects 2, 4 or 8 rows, or 1 with inplace=True")

        qk, value, scalar = step_ports(self.rows, paired=True)
        inputs = (qk, qk, value, scalar, scalar, STATE)
        names = STEP_NAMES
        if self.inplace:
            inputs += (CONV_HISTORY, CONV_HISTORY)
            names += ("NextHistory", "History")
        spec = KernelSpecV2(
            name=self.name,
            inputs=inputs,
            outputs=(value,) if self.inplace else (STATE, value),
            lut_header=table_blob(exp_payload())[1],
            writable_inputs=(5, 7) if self.inplace else (),
        )
        config = ConfigHeader.from_spec(
            spec,
            filename="gdr_block_config_gen.h",
            namespace="tiiny::gdr::gen",
            input_names=names,
            output_names=("Readout",) if self.inplace else ("NextState", "Readout"),
            constants=(
                ("unsigned", "Steps", f"{self.rows}u"),
                ("bool", "PairedQk", "true"),
                ("bool", "Inplace", str(self.inplace).lower()),
                ("unsigned", "HistoryBytes", f"{HISTORY_BYTES}u"),
            ),
            sm=decode_layout(True, steps=self.rows, inplace=self.inplace),
        )
        return KernelPlan(spec, config=config, variant="vp4_update" if self.inplace else "vp4_block")

    def build(self) -> Kernel:
        return self.from_file(
            CSRC / "gdr_block.cpp",
            lut=table_blob(exp_payload())[0],
            op_kind="recurrent",
            rv0_safe=True,
        )
