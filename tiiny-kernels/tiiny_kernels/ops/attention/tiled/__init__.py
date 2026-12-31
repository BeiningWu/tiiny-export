"""Native Q384/Q128 tiled attention built either from a prebuilt block archive or directly from source."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ....kernel_op import KernelPlan
from ....recipe import Kernel
from ....spec import KernelSpec
from .._base import PlannedAttentionOp
from ..profile import LUT_HEADER, Q384_PROFILE, TILE, attention_ports, exponent_table, rectangular_ports, split_kv_ports
from ..window_plan import build_window, window_plan
from .manifest import read_layout


_ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class TiledAttentionOp(PlannedAttentionOp):
    """Single-step source-to-bundle tiled Q384/Q128 attention (Multi-TU, no offline CLI needed)."""

    heads: int = Q384_PROFILE.heads
    capacity: int = Q384_PROFILE.capacity
    short_tail: bool = True
    single: bool = False
    q_capacity: int | None = None
    prefix_capacity: int | None = None
    kv_heads: int | None = None
    trim_mask_tail: bool = False
    skip_prefix_tail_zero: bool = False

    def build_plan(self) -> KernelPlan:
        if self.trim_mask_tail and (self.single or self.prefix_capacity is not None or self.q_capacity is not None):
            raise ValueError("trim_mask_tail is only supported for square dense tiled_attention")
        if self.kv_heads is not None and self.prefix_capacity is None:
            raise ValueError("kv_heads is only supported for split_kv tiled attention")
        if self.skip_prefix_tail_zero and self.prefix_capacity is None:
            raise ValueError("skip_prefix_tail_zero is only supported for split_kv tiled attention")
        split_kv = self.prefix_capacity is not None
        rectangular = not split_kv and self.q_capacity is not None
        if self.prefix_capacity is not None:
            if self.single or self.q_capacity is None:
                raise ValueError("prefix_capacity requires single=False and explicit q_capacity")
            inputs, output = split_kv_ports(
                self.heads, self.q_capacity, self.prefix_capacity, self.capacity, kv_heads=self.kv_heads
            )
        elif self.q_capacity is not None:
            if self.single:
                raise ValueError("q_capacity is unsupported when single=True")
            inputs, output = rectangular_ports(self.heads, self.q_capacity, self.capacity)
        else:
            inputs, output = attention_ports(full_sequence=not self.single, heads=self.heads, capacity=self.capacity)
        return window_plan(
            KernelSpec(self.name, inputs, output, lut_header=LUT_HEADER),
            variant="tiled_split_kv" if split_kv else ("tiled_rectangular" if rectangular else "tiled"),
            short_tail=self.short_tail,
            single=self.single,
            rectangular=rectangular,
            split_kv=split_kv,
            trim_mask_tail=self.trim_mask_tail,
            skip_prefix_tail_zero=self.skip_prefix_tail_zero,
        )

    @property
    def name(self) -> str:
        if self.single:
            return TILE.name
        return "split_kv_tiled_attention" if self.prefix_capacity is not None else "tiled_attention"

    def validate_bundle(self, directory: Path) -> None:
        from ....xh2.bundle import inspect_bundle
        from ..binding import _require_attention_lut

        is_flash = not self.single and self.prefix_capacity is None
        _require_attention_lut(directory, "flash_attention" if is_flash else self.name)
        if is_flash and self.q_capacity is None and (directory / "model.json").is_file():
            # Experimental TE shares V5's ports and exponent table. Reject TE archives.
            info = inspect_bundle(directory)
            if info.symbol.startswith("sdk_part_te_attention_"):
                raise ValueError("te_attention is experimental and cannot be bound as flash_attention")

    def bind(self, directory: str | Path, *, reference=None, name: str | None = None):
        default_name = "flash_attention" if not self.single and self.prefix_capacity is None else None
        effective_name = default_name if name is None else name
        return super().bind(directory, reference=reference, name=effective_name)

    def build(self) -> Kernel:
        return build_window(self.plan, _ROOT / "entry.cpp", split_kv=self.prefix_capacity is not None)


def build_tiled_attention(
    *,
    heads: int = Q384_PROFILE.heads,
    capacity: int = Q384_PROFILE.capacity,
    short_tail: bool = True,
    single: bool = False,
    q_capacity: int | None = None,
    prefix_capacity: int | None = None,
    kv_heads: int | None = None,
    trim_mask_tail: bool = False,
    skip_prefix_tail_zero: bool = False,
) -> Kernel:
    """Build a self-contained multi-TU tiled attention Kernel directly from package sources."""
    return TiledAttentionOp(
        heads=8 if single else heads,
        capacity=capacity,
        short_tail=False if single else short_tail,
        single=single,
        q_capacity=q_capacity,
        prefix_capacity=prefix_capacity,
        kv_heads=kv_heads,
        trim_mask_tail=trim_mask_tail,
        skip_prefix_tail_zero=skip_prefix_tail_zero,
    ).build()


def build_split_kv_tiled_attention(
    *,
    heads: int,
    q_capacity: int,
    prefix_capacity: int,
    cur_capacity: int,
    kv_heads: int | None = None,
    short_tail: bool = True,
    skip_prefix_tail_zero: bool = False,
) -> Kernel:
    """Build a split prefix+current KV tiled attention Kernel."""
    return build_tiled_attention(
        heads=heads,
        capacity=cur_capacity,
        short_tail=short_tail,
        single=False,
        q_capacity=q_capacity,
        prefix_capacity=prefix_capacity,
        kv_heads=kv_heads,
        skip_prefix_tail_zero=skip_prefix_tail_zero,
    )


def tiled_attention(archive: Path, *, heads: int = Q384_PROFILE.heads, short_tail: bool = False) -> Kernel:
    """Build a standalone Q384 schedule against a prebuilt block archive."""
    if not isinstance(short_tail, bool):
        raise TypeError("short_tail must be a bool")
    return _kernel(archive, heads=heads, single=False, short_tail=short_tail)


def single_window_attention(archive: Path) -> Kernel:
    """Run eight 384-row query heads with an explicit KV block count and zero-mask flags."""
    return _kernel(archive, heads=8, single=True, short_tail=False)


def _kernel(archive: Path, *, heads: int, single: bool, short_tail: bool) -> Kernel:
    archive = Path(archive).resolve()
    layout = read_layout(archive, "blocks")
    op = TiledAttentionOp(heads=heads, capacity=layout.capacity, single=single, short_tail=short_tail)
    return op.from_file(
        _ROOT / "entry.cpp", dependency=archive, lut=exponent_table(), op_kind="attention", variant="tiled_archive"
    )
