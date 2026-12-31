"""Two-core 8-tile pipelined row gather with optional mask-tail trimming."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ...kernel_op import KernelPlan, PlannedKernelOp
from ...recipe import Kernel
from ...spec import KernelSpec, Port
from ...xh2.config_gen import ConfigHeader, SmAllocation, SmLayout


_CSRC = Path(__file__).resolve().parent / "csrc" / "gather_rows.cpp"
_SM_LIMIT_BYTES = 64 * 1024
_MAX_DMA_CHUNKS = 4096


@dataclass(frozen=True)
class GatherRowsOp(PlannedKernelOp):
    """Gather ``out_rows`` rows of FP16 width from a ``(table_rows, width)`` GM table."""

    table_rows: int
    out_rows: int
    width: int
    index_2d: bool = False
    mask_offset: int = 0
    mask_len: int = 0
    zero_align: int = 0

    @property
    def name(self) -> str:
        return "gather_rows"

    def _ports(self) -> tuple[tuple[Port, ...], Port]:
        table = Port((self.table_rows, self.width), "128C", (1, 128))
        indices = (
            Port((1, self.out_rows), "64C", (1, 64), dtype="int32")
            if self.index_2d
            else Port((self.out_rows,), "64C", (64,), dtype="int32")
        )
        inputs: list[Port] = [table, indices]
        if self.mask_len > 0:
            inputs.append(Port((1, self.mask_len), "128C", (1, 128)))
        output = Port((self.out_rows, self.width), "128C", (1, 128))
        return tuple(inputs), output

    def build_plan(self) -> KernelPlan:
        ints = (self.table_rows, self.out_rows, self.width, self.mask_offset, self.mask_len, self.zero_align)
        if any(type(v) is not int for v in ints):
            raise TypeError("GatherRowsProblem integer fields must be ints")
        if type(self.index_2d) is not bool:
            raise TypeError("index_2d must be a bool")
        if self.table_rows <= 0:
            raise ValueError("table_rows must be positive")
        if self.out_rows <= 0 or self.out_rows % 64:
            raise ValueError("out_rows must be a positive multiple of 64")
        if self.width <= 0 or self.width % 128:
            raise ValueError("width must be a positive multiple of 128")
        if self.mask_len < 0 or (self.mask_len and self.mask_len % 128):
            raise ValueError("mask_len must be 0 or a positive multiple of 128")
        if not 0 <= self.mask_offset <= self.mask_len:
            raise ValueError("mask_offset must satisfy 0 <= mask_offset <= mask_len")
        if self.mask_len > 0 and self.mask_len - self.mask_offset < self.out_rows:
            raise ValueError("mask_len - mask_offset must cover out_rows")
        if self.zero_align < 0:
            raise ValueError("zero_align must be non-negative")
        row_bytes = self.width * 2
        if row_bytes // 64 > _MAX_DMA_CHUNKS:
            raise ValueError(f"row_bytes ({row_bytes}) exceeds LocalDma64 chunk limit ({_MAX_DMA_CHUNKS * 64})")
        use_zero = self.mask_len > 0 and self.zero_align > 0
        sm_slots = 5 if use_zero else 4
        if sm_slots * row_bytes > _SM_LIMIT_BYTES:
            raise ValueError(f"{sm_slots} SM ring slots of {row_bytes} B exceed {_SM_LIMIT_BYTES} B tile SM budget")

        inputs, output = self._ports()
        spec = KernelSpec(self.name, inputs, output)
        sm = SmLayout(
            (
                SmAllocation("RingSlots", 0, 4 * row_bytes),
                SmAllocation("ZeroBank", 4 * row_bytes, row_bytes if use_zero else 0),
            ),
            limit_bytes=_SM_LIMIT_BYTES,
        )
        input_names = ("Table", "Indices", "Mask") if self.mask_len > 0 else ("Table", "Indices")
        config = ConfigHeader.from_spec(
            spec,
            filename="gather_rows_config_gen.h",
            namespace="tiiny::gather::gen",
            input_names=input_names,
            constants=(
                ("int32_t", "TableRows", str(self.table_rows)),
                ("unsigned", "OutRows", f"{self.out_rows}u"),
                ("unsigned", "Width", f"{self.width}u"),
                ("unsigned", "MaskOffset", f"{self.mask_offset}u"),
                ("unsigned", "MaskLen", f"{self.mask_len}u"),
                ("unsigned", "ZeroAlign", f"{self.zero_align}u"),
            ),
            sm=sm,
        )
        return KernelPlan(spec=spec, config=config, variant="dma_pipelined")

    def build(self) -> Kernel:
        return self.from_file(_CSRC, op_kind="gather")


GatherRowsProblem = GatherRowsOp


def build_gather_rows(
    *,
    table_rows: int,
    out_rows: int,
    width: int,
    index_2d: bool = False,
    mask_offset: int = 0,
    mask_len: int = 0,
    zero_align: int = 0,
) -> Kernel:
    """Build an 8-tile pipelined row gather Kernel."""
    return GatherRowsProblem(
        table_rows=table_rows,
        out_rows=out_rows,
        width=width,
        index_2d=index_2d,
        mask_offset=mask_offset,
        mask_len=mask_len,
        zero_align=zero_align,
    ).build()


def gather_rows(
    directory: str | Path,
    *,
    table_rows: int,
    out_rows: int,
    width: int,
    index_2d: bool = False,
    mask_offset: int = 0,
    mask_len: int = 0,
    zero_align: int = 0,
):
    """Bind a precompiled ``gather_rows`` XH2 kernel bundle as an ExternalStage."""
    return GatherRowsProblem(
        table_rows=table_rows,
        out_rows=out_rows,
        width=width,
        index_2d=index_2d,
        mask_offset=mask_offset,
        mask_len=mask_len,
        zero_align=zero_align,
    ).bind(directory)


__all__ = [
    "GatherRowsOp",
    "GatherRowsProblem",
    "build_gather_rows",
    "gather_rows",
]
