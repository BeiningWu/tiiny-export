"""Dynamic prefix-cache helpers: FP16 KV packer (128C -> HMFP8 256W) and split mask preparer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ....kernel_op import KernelPlan, PlannedKernelOp
from ....recipe import Kernel
from ....spec import KernelSpec, Port
from ....xh2.config_gen import ConfigHeader
from ....xh2.resources import SmAllocation, SmLayout, sm_sequence


_CSRC = Path(__file__).resolve().parent / "csrc"
_HEAD_DIM = 128


def _validate_capacity(name: str, value: int, alignment: int) -> None:
    if type(value) is not int or not 0 < value < (1 << 31) or value % alignment:
        raise ValueError(f"{name} must be a positive int32 multiple of {alignment}, got {value}")


def _prefix_inputs(kv_heads: int, in_capacity: int, out_capacity: int) -> tuple[Port, ...]:
    if type(kv_heads) is not int or not 0 < kv_heads < (1 << 31):
        raise ValueError(f"kv_heads must be a positive int32, got {kv_heads}")
    _validate_capacity("in_capacity", in_capacity, 128)
    _validate_capacity("out_capacity", out_capacity, 1024)
    if in_capacity > out_capacity:
        raise ValueError(f"in_capacity ({in_capacity}) must not exceed out_capacity ({out_capacity})")
    return (
        Port((1, kv_heads, in_capacity, _HEAD_DIM), "128C", (1, 1, 1, 128)),
        Port((1,), "64C", (64,), "int32"),
    )


def prefix_pack_ports(
    kv_heads: int,
    out_heads: int,
    in_capacity: int,
    out_capacity: int,
    axis: int,
) -> tuple[tuple[Port, ...], Port]:
    """Input FP16 KV (128C) and active past_len -> HMFP8 256W output with GQA head replication."""
    inputs = _prefix_inputs(kv_heads, in_capacity, out_capacity)
    if type(out_heads) is not int or not kv_heads <= out_heads < (1 << 31) or out_heads % kv_heads:
        raise ValueError(f"out_heads ({out_heads}) must be a positive int32 multiple of kv_heads ({kv_heads})")
    if type(axis) is not int or axis not in (2, 3):
        raise ValueError(f"axis must be 2 (V) or 3 (K), got {axis}")
    if out_capacity // 64 >= 1 << 20:
        raise ValueError("out_capacity exceeds the 20-bit K/V DMA pitch")
    strides = (0, out_capacity * _HEAD_DIM, 1, out_capacity)
    output = Port(
        (1, out_heads, out_capacity, _HEAD_DIM),
        "256W",
        (1, 1, 256, 1),
        dtype="int8",
        axis=axis,
        strides=strides,
    )
    return inputs, output


def prefix_k_mean_ports(
    kv_heads: int,
    in_capacity: int,
    out_capacity: int,
) -> tuple[tuple[Port, ...], Port]:
    """Input FP16 K (128C) and active past_len -> per-1024-token block means in FP16 128C."""
    inputs = _prefix_inputs(kv_heads, in_capacity, out_capacity)
    output = Port((1, kv_heads, out_capacity // 1024, _HEAD_DIM), "128C", (1, 1, 1, 128))
    return inputs, output


def split_mask_prepare_ports(
    in_capacity: int,
    prefix_aligned: int,
    cur_aligned: int,
) -> tuple[tuple[Port, ...], Port]:
    """Concatenated FP16 mask (past+cur) and lengths -> two 1024-aligned segments in one buffer."""
    _validate_capacity("in_capacity", in_capacity, 128)
    _validate_capacity("prefix_aligned", prefix_aligned, 1024)
    _validate_capacity("cur_aligned", cur_aligned, 1024)
    if prefix_aligned + cur_aligned >= 1 << 31:
        raise ValueError("prefix and current lengths must fit the int32 active mask length")
    inputs = (
        Port((1, 1, 1, in_capacity), "128C", (1, 1, 1, 128)),
        Port((1,), "64C", (64,), "int32"),
        Port((1,), "64C", (64,), "int32"),
    )
    output = Port((1, 1, 1, prefix_aligned + cur_aligned), "128C", (1, 1, 1, 128))
    return inputs, output


def _pack_layout(axis: int) -> SmLayout:
    # The K path packs before transposing. The V path transposes the full FP16 tile.
    elements = 128 * 64 if axis == 3 else 256 * 32
    fp16_bytes = 2 * elements
    mid_bytes = elements if axis == 3 else fp16_bytes
    return SmLayout(
        (
            SmAllocation("ZeroSeed", 0, fp16_bytes, phases=("clear",)),
            *sm_sequence(0, ("pack",), ("Input0", fp16_bytes), ("Input1", fp16_bytes)),
            SmAllocation("Mid0", 2 * fp16_bytes, mid_bytes),
            SmAllocation("Mid1", 3 * fp16_bytes, mid_bytes),
            *sm_sequence(4 * fp16_bytes, ("kernel",), ("Output0", elements), ("Output1", elements), ("Zero", elements)),
        ),
        completed_before=(("clear", "pack"),),
    )


def _prefix_plan(
    spec: KernelSpec,
    sm: SmLayout,
    inputs: tuple[str, ...],
    *,
    geometry: tuple[tuple[str, int], ...],
    variant: str | None = None,
) -> KernelPlan:
    config = ConfigHeader.from_spec(
        spec,
        filename=f"{spec.name}_config_gen.h",
        namespace=f"tiiny::attention::{spec.name}",
        input_names=inputs,
        sm=sm,
        constants=tuple(("int32_t", key, str(value)) for key, value in geometry),
    )
    return KernelPlan(spec, config=config, variant=variant or spec.name)


@dataclass(frozen=True)
class PrefixPackFp16Op(PlannedKernelOp):
    """Dynamic active-prefix FP16 128C -> HMFP8 256W packer with GQA head replication."""

    kv_heads: int = 8
    out_heads: int = 32
    in_capacity: int = 12288
    out_capacity: int = 12288
    axis: int = 3

    @property
    def name(self) -> str:
        return "prefix_pack_fp16"

    def build_plan(self) -> KernelPlan:
        inputs, output = prefix_pack_ports(
            self.kv_heads, self.out_heads, self.in_capacity, self.out_capacity, self.axis
        )
        return _prefix_plan(
            KernelSpec(self.name, inputs, output),
            _pack_layout(self.axis),
            ("Prefix", "PastLength"),
            geometry=(
                ("KvHeads", self.kv_heads),
                ("OutHeads", self.out_heads),
                ("InCapacity", self.in_capacity),
                ("OutCapacity", self.out_capacity),
                ("Axis", self.axis),
            ),
            variant=f"prefix_pack_fp16_axis{self.axis}",
        )

    def build(self) -> Kernel:
        return self.from_file(_CSRC / "pack_fp16.cpp", op_kind="attention")


@dataclass(frozen=True)
class SplitMaskPrepareOp(PlannedKernelOp):
    """Prepare two 1024-aligned mask segments (prefix + current) with -65504 tail fill."""

    in_capacity: int = 16896
    prefix_aligned: int = 12288
    cur_aligned: int = 5120

    @property
    def name(self) -> str:
        return "split_mask_prepare"

    def build_plan(self) -> KernelPlan:
        inputs, output = split_mask_prepare_ports(self.in_capacity, self.prefix_aligned, self.cur_aligned)
        # One hart copies GM to GM via the D-cache and never reserves SM.
        return _prefix_plan(
            KernelSpec(self.name, inputs, output),
            SmLayout(()),
            ("Mask", "PastLength", "CurrentLength"),
            geometry=(
                ("InCapacity", self.in_capacity),
                ("PrefixAligned", self.prefix_aligned),
                ("CurrentAligned", self.cur_aligned),
            ),
        )

    def build(self) -> Kernel:
        return self.from_file(_CSRC / "mask_prepare.cpp", op_kind="attention")


@dataclass(frozen=True)
class PrefixKMeanFp16Op(PlannedKernelOp):
    """Per-1024-token block mean over active FP16 prefix Keys for block-sparse routing."""

    kv_heads: int = 8
    in_capacity: int = 12288
    out_capacity: int = 12288

    @property
    def name(self) -> str:
        return "prefix_k_mean_fp16"

    def build_plan(self) -> KernelPlan:
        inputs, output = prefix_k_mean_ports(self.kv_heads, self.in_capacity, self.out_capacity)
        sm = SmLayout((SmAllocation("Input", 0, 128 * 64), SmAllocation("Output", 16 * 1024, 64)))
        return _prefix_plan(
            KernelSpec(self.name, inputs, output),
            sm,
            ("Keys", "PastLength"),
            geometry=(("KvHeads", self.kv_heads), ("InCapacity", self.in_capacity), ("OutCapacity", self.out_capacity)),
        )

    def build(self) -> Kernel:
        return self.from_file(_CSRC / "k_mean_fp16.cpp", op_kind="attention")


def build_prefix_pack_fp16(
    *,
    kv_heads: int,
    out_heads: int,
    in_capacity: int,
    out_capacity: int,
    axis: int,
) -> Kernel:
    """Build a dynamic active-prefix FP16 -> HMFP8 256W packing Kernel."""
    return PrefixPackFp16Op(
        kv_heads=kv_heads,
        out_heads=out_heads,
        in_capacity=in_capacity,
        out_capacity=out_capacity,
        axis=axis,
    ).build()


def build_prefix_k_mean_fp16(
    *,
    kv_heads: int,
    in_capacity: int,
    out_capacity: int,
) -> Kernel:
    """Build a dynamic active-prefix FP16 K 1024-block mean Kernel."""
    return PrefixKMeanFp16Op(
        kv_heads=kv_heads,
        in_capacity=in_capacity,
        out_capacity=out_capacity,
    ).build()


def build_split_mask_prepare(
    *,
    in_capacity: int,
    prefix_aligned: int,
    cur_aligned: int,
) -> Kernel:
    """Build a split prefix+current mask alignment Kernel."""
    return SplitMaskPrepareOp(
        in_capacity=in_capacity,
        prefix_aligned=prefix_aligned,
        cur_aligned=cur_aligned,
    ).build()


def prefix_pack_fp16(
    directory: str | Path,
    *,
    kv_heads: int,
    out_heads: int,
    in_capacity: int,
    out_capacity: int,
    axis: int,
    reference=None,
):
    """Bind precompiled prefix_pack_fp16 as an ExternalStage."""
    op = PrefixPackFp16Op(
        kv_heads=kv_heads,
        out_heads=out_heads,
        in_capacity=in_capacity,
        out_capacity=out_capacity,
        axis=axis,
    )
    return op.bind(directory, reference=reference)


def prefix_k_mean_fp16(
    directory: str | Path,
    *,
    kv_heads: int,
    in_capacity: int,
    out_capacity: int,
    reference=None,
):
    """Bind precompiled prefix_k_mean_fp16 as an ExternalStage."""
    op = PrefixKMeanFp16Op(kv_heads=kv_heads, in_capacity=in_capacity, out_capacity=out_capacity)
    return op.bind(directory, reference=reference)


def split_mask_prepare(
    directory: str | Path,
    *,
    in_capacity: int,
    prefix_aligned: int,
    cur_aligned: int,
    reference=None,
):
    """Bind precompiled split_mask_prepare as an ExternalStage."""
    op = SplitMaskPrepareOp(in_capacity=in_capacity, prefix_aligned=prefix_aligned, cur_aligned=cur_aligned)
    return op.bind(directory, reference=reference)


__all__ = [
    "PrefixKMeanFp16Op",
    "PrefixPackFp16Op",
    "SplitMaskPrepareOp",
    "build_prefix_k_mean_fp16",
    "build_prefix_pack_fp16",
    "build_split_mask_prepare",
    "prefix_k_mean_fp16",
    "prefix_k_mean_ports",
    "prefix_pack_fp16",
    "prefix_pack_ports",
    "split_mask_prepare",
    "split_mask_prepare_ports",
]
