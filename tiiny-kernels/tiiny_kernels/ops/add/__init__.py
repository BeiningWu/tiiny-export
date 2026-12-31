"""Two-core RVV addition."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ...kernel_op import KernelPlan, PlannedKernelOp
from ...recipe import Kernel
from ...spec import KernelSpec, Port
from ...xh2.config_gen import ConfigHeader
from ...xh2.linear import CORES, TILES_PER_CORE
from ...xh2.resources import SmAllocation, SmLayout


_MAX_TILE_BYTES = 64 * 1024


@dataclass(frozen=True)
class AddOp(PlannedKernelOp):
    """Two-core FP16 RVV elementwise Add with compile-time and host geometry checks."""

    rows: int = 128
    width: int = 128

    @property
    def name(self) -> str:
        return "rvv_add"

    def build_plan(self) -> KernelPlan:
        if type(self.rows) is not int or type(self.width) is not int or self.rows <= 0 or self.width <= 0:
            raise ValueError("Add requires positive integer rows and width")
        if self.width % 128:
            raise ValueError("Add width must be a multiple of 128 (128C layout)")
        total_bytes = self.rows * self.width * 2
        if total_bytes % (CORES * TILES_PER_CORE):
            raise ValueError("Add tensor size must divide evenly across 8 tiles")
        tile_bytes = total_bytes // (CORES * TILES_PER_CORE)
        if tile_bytes % 64 or tile_bytes > _MAX_TILE_BYTES:
            raise ValueError(f"Per-tile Add slice ({tile_bytes} B) must be 64-byte aligned and <= {_MAX_TILE_BYTES} B")

        port = Port((1, self.rows, self.width), "128C", (1, 1, 128))
        spec = KernelSpec(self.name, (port, port), port)
        # Reuse the left input for the output after each vector has been read.
        sm = SmLayout((SmAllocation("left", 0, tile_bytes), SmAllocation("right", _MAX_TILE_BYTES, tile_bytes)))
        config = ConfigHeader.from_spec(
            spec,
            filename="add_config_gen.h",
            namespace="tiiny::add::gen",
            input_names=("Left", "Right"),
            sm=sm,
            constants=(
                ("unsigned", "Rows", f"{self.rows}u"),
                ("unsigned", "Width", f"{self.width}u"),
                ("unsigned", "TileBytes", f"{tile_bytes}u"),
            ),
        )
        return KernelPlan(spec, config=config, variant="rvv")

    def build(self) -> Kernel:
        return self.from_file(Path(__file__).parent / "csrc" / "add_rvv.cpp", op_kind="add", rv0_safe=True)


def add(rows: int = 128, width: int = 128) -> Kernel:
    """Two-core FP16 Add from the validated RVV implementation."""
    return AddOp(rows=rows, width=width).build()
