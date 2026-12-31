"""Row-wise FP16 residual and RMS normalization with a shared scale port."""

import math
import struct
from dataclasses import dataclass, field
from pathlib import Path

from ...compiler.schedules import RowSchedule
from ...compiler.shapes import check_primary_shape
from ...kernel_op import KernelPlan, PlannedKernelOp
from ...recipe import Kernel
from ...spec import KernelSpecV2, Port
from ...xh2.config_gen import ConfigHeader
from ...xh2.resources import SmAllocation, SmLayout


_ENTRY = Path(__file__).parent / "csrc" / "residual_rmsnorm.cpp"
_BANK_BYTES = 64 * 1024


@dataclass(frozen=True)
class ResidualRMSNormOp(PlannedKernelOp):
    """Return the residual sum and its RMS-normalized value with a shared FP16 scale."""

    rows: int
    hidden_size: int
    eps: float = 1e-6
    schedule: RowSchedule = field(default_factory=RowSchedule, kw_only=True)
    weight_name: str = field(default="weight", kw_only=True)

    @property
    def name(self) -> str:
        return "residual_rmsnorm"

    @property
    def batch_limit(self) -> int:
        """Compile the same row specialization for a given shape and schedule."""
        return self.schedule.resolve_batch(self.rows, self.hidden_size)

    @property
    def batch_rows(self) -> int:
        # Match row::normalize's comparison after converting both operands to FP32.
        eps, threshold = struct.unpack("<ff", struct.pack("<ff", self.eps, 1e-9))
        return self.batch_limit if eps >= threshold else 1

    def build_plan(self) -> KernelPlan:
        shape = (1, self.rows, self.hidden_size)
        check_primary_shape(shape)
        if self.hidden_size > _BANK_BYTES // 2 or self.hidden_size % 128:
            raise ValueError("hidden_size must be 128C aligned and fit one 64 KiB bank")
        if not math.isfinite(self.eps) or not 1e-30 <= self.eps <= 1:
            raise ValueError("eps must be finite and in [1e-30, 1]")
        if not isinstance(self.schedule, RowSchedule):
            raise TypeError("ResidualRMSNorm requires a RowSchedule")

        x = Port(shape, "128C", (1, 1, 128))
        w = Port((self.hidden_size,), "128C", (128,))
        spec = KernelSpecV2(name=self.name, inputs=(x, x), outputs=(x, x), weights=((self.weight_name, w),))
        batch = self.batch_rows
        row_bytes = self.hidden_size * 2
        # Both results are stored from the first bank. Each VP dot writes one 64-byte line.
        sm = SmLayout(
            (
                SmAllocation("Input", 0, batch * row_bytes),
                SmAllocation("Residual", _BANK_BYTES, batch * row_bytes),
                SmAllocation("Scale", 2 * _BANK_BYTES, row_bytes),
                SmAllocation("SumSquares", 4 * _BANK_BYTES, batch * 64),
            )
        )
        header = ConfigHeader.from_spec(
            spec,
            filename="residual_rmsnorm_config_gen.h",
            namespace="tiiny::normalization::gen",
            input_names=("Input", "Residual"),
            output_names=("Sum", "Normalized"),
            weight_names={self.weight_name: "Scale"},
            sm=sm,
            constants=(
                ("uint64_t", "Rows", f"{self.rows}ull"),
                ("unsigned", "Width", f"{self.hidden_size}u"),
                ("unsigned", "BatchLimit", f"{self.batch_limit}u"),
                ("unsigned", "BatchRows", f"{batch}u"),
                ("float", "Epsilon", f"{float(self.eps)}f"),
            ),
        )
        return KernelPlan(spec, config=header, variant="residual_rms_norm")

    def build(self, *, name: str | None = None) -> Kernel:
        return self.from_file(_ENTRY, name=name, op_kind="row_reduce", rv0_safe=True)


ResidualRMSNorm = ResidualRMSNormOp
