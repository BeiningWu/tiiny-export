"""Shared ABI, layout and expert table checks for the three MoE entries."""

from pathlib import Path

from ...kernel_op import KernelPlan, PlannedKernelOp
from ...recipe import Kernel
from ...spec import KernelSpecV2
from ...weights import SSFP
from ...xh2.config_gen import ConfigHeader
from ...xh2.linear import TILES_PER_CORE
from ...xh2.lut import silu_payload
from ...xh2.resources import SmLayout
from ...xh2.weights import WeightLayout
from .layout import EXPERTS
from .tables import moe_layouts, moe_spec, packed_tables


_ROOT = Path(__file__).resolve().parent


class MoEOp(PlannedKernelOp):
    @property
    def weight_layouts(self) -> tuple[WeightLayout, ...]:
        """MoE callers iterate the layouts directly and use each table's own role."""
        return tuple(layout for _, layout in self.plan.weight_layouts)

    def _entry(self, source: str, lut: bytes, *, check_rvv: bool | None = None) -> Kernel:
        return self.from_file(
            _ROOT / "csrc" / source, include_dirs=(_ROOT,), lut=lut, op_kind="moe", check_rvv=check_rvv
        )


def expert_plan(
    spec: KernelSpecV2,
    layouts: tuple[WeightLayout, ...],
    sm: SmLayout,
    *,
    filename: str,
    variant: str,
    constants: tuple[tuple[str, str, str], ...],
) -> KernelPlan:
    # Gate, Up and Down transpose geometry but share byte strides.
    gate, up, down = layouts[:3]
    if gate.segments != up.segments or gate.segments != down.segments:
        raise ValueError("Expected equal byte strides across expert projections")
    shards = TILES_PER_CORE * EXPERTS
    (_, _, m), (_, exp, e), (_, sig, s) = gate.segments
    fused = bool(spec.workspaces)
    config = ConfigHeader.from_spec(
        spec,
        filename=filename,
        namespace="tiiny::moe::gen",
        input_names=("Hidden", "Logits") if fused else ("Hidden",),
        workspace_names=("Workspace",) if fused else (),
        constants=(
            ("unsigned", "Rows", f"{spec.inputs[0].shape[1]}u"),
            ("unsigned", "RoutedBits", f"{gate.bits}u"),
            ("unsigned", "MantissaStride", f"{m // EXPERTS}u"),
            ("unsigned", "ExponentOffset", f"{exp}u"),
            ("unsigned", "ExponentStride", f"{e // shards}u"),
            ("unsigned", "SignificandOffset", f"{sig}u"),
            ("unsigned", "SignificandStride", f"{s // shards}u"),
            *constants,
        ),
        sm=sm,
    )
    return KernelPlan(spec, config=config, weight_layouts=tuple((w.role, w) for w in layouts), variant=variant)


def routed_plan(
    name: str,
    rows: int,
    sm: SmLayout,
    *,
    filename: str,
    variant: str,
    wb_order: bool,
    routed_quant: SSFP,
    shared_quant: SSFP,
    workspace_bytes: int,
    constants: tuple[tuple[str, str, str], ...],
) -> KernelPlan:
    layouts = moe_layouts(wb_order, routed_quant=routed_quant, shared_quant=shared_quant)
    shared = layouts[3]
    if any(layout.segments != shared.segments for layout in layouts[4:]):
        raise ValueError("Expected equal byte strides across shared projections")
    (_, _, mantissa_bytes), (_, _, record_bytes) = shared.segments
    _, descriptor = packed_tables()
    spec = moe_spec(name, rows, layouts, workspace_bytes, descriptor)
    size = spec.workspaces[0].describe(0, "workspace")["mem_size"]
    return expert_plan(
        spec,
        layouts,
        sm,
        filename=filename,
        variant=variant,
        constants=(
            ("bool", "WbOrder", str(wb_order).lower()),
            ("unsigned", "SharedBits", f"{shared.bits}u"),
            ("unsigned", "SharedMantissaBytes", f"{mantissa_bytes}u"),
            ("unsigned", "SharedRecordBytes", f"{record_bytes}u"),
            ("unsigned", "LogitWidth", f"{spec.inputs[1].shape[-1]}u"),
            ("unsigned", "WorkspaceBytes", f"{size}u"),
            ("unsigned", "LutMemspace", f"{descriptor['headers'][0]['memspace']}u"),
            ("unsigned", "TableStride", f"{len(silu_payload())}u"),
            ("unsigned", "LutBytes", f"{descriptor['total_size']}u"),
            *constants,
        ),
    )
