"""Native D=256 Q384xKV1024 paired deferred-norm attention (pure C++, multi-TU)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ....kernel_op import KernelPlan
from ....recipe import Kernel
from ....spec import KernelSpec, Port
from .._base import PlannedAttentionOp
from ..dim_layouts import d256_layout
from ..dim_plan import build_attention, dimension_plan
from ..profile import LUT_HEADER, Q384_PROFILE, sparse_score_grid
from ..window_plan import validate_score_scale


_CSRC = Path(__file__).resolve().parent / "csrc"

_BLOCKS = tuple((f"d256_{role}", f"block_{role}.cpp") for role in ("solo", "left", "right"))
_INPUTS = ("Query", "Key", "Value", "Mask", "ActiveTokens")
D256_MAX_CAPACITY = 129024


def validate_d256_geometry(heads: int, capacity: int, *, head_multiple: int = 8) -> None:
    if type(head_multiple) is not int or head_multiple not in (2, 8):
        raise ValueError("head_multiple must be 2 or 8")
    min_heads = 8 if head_multiple == 2 else head_multiple
    if type(heads) is not int or not min_heads <= heads <= 64 or heads % head_multiple:
        raise ValueError(f"heads must be a multiple of {head_multiple} in [{min_heads}, 64]")
    if type(capacity) is not int or not 0 < capacity <= D256_MAX_CAPACITY or capacity % 3072:
        raise ValueError(f"capacity must be a positive multiple of 3072 (lcm(384, 1024)) up to {D256_MAX_CAPACITY}")


def d256_ports(heads: int, capacity: int) -> tuple[tuple[Port, ...], Port]:
    """Prescaled FP16 Q (256C), G32E8 K/V (256W), mask (128C), and active length -> FP16 O (128C)."""
    validate_d256_geometry(heads, capacity, head_multiple=2)
    shape = (1, heads, capacity, 256)

    def packed(axis: int) -> Port:
        strides = (0, capacity * 256, 1, capacity)
        return Port(shape, "256W", (1, 1, 256, 1), dtype="int8", axis=axis, strides=strides)

    inputs = (
        Port(shape, "256C", (1, 1, 1, 256)),
        packed(axis=3),
        packed(axis=2),
        Port((1, 1, 1, capacity), "128C", (1, 1, 1, 128)),
        Port((1,), "64C", (64,), "int32"),
    )
    return inputs, Port(shape, "128C", (1, 1, 1, 128))


def d256_sparse_ports(
    heads: int,
    capacity: int,
    *,
    requested_p_dtype: str = "float16",
) -> tuple[tuple[Port, ...], Port]:
    """Prescaled FP16 Q (256C), G32E8 K/V (256W), mask, active length, Q768 scores, and top-p -> FP16 O (128C)."""
    if requested_p_dtype not in ("float16", "float32"):
        raise ValueError(f"requested_p_dtype must be float16 or float32, got {requested_p_dtype!r}")
    validate_d256_geometry(heads, capacity, head_multiple=8)
    base_inputs, output = d256_ports(heads, capacity)
    q_pairs, score_cols = sparse_score_grid(capacity)
    scores = Port((1, heads // 4, q_pairs, score_cols), "128C", (1, 1, 1, score_cols))
    requested_p = Port((1,), "64C", (64,), requested_p_dtype)
    return (*base_inputs, scores, requested_p), output


@dataclass(frozen=True)
class D256AttentionOp(PlannedAttentionOp):
    """Pure-C++ multi-TU D=256 Q384xKV1024 paired deferred-norm attention."""

    heads: int = 16
    capacity: int = 49152

    @property
    def name(self) -> str:
        return "d256_attention"

    def build_plan(self) -> KernelPlan:
        inputs, output = d256_ports(self.heads, self.capacity)
        scan_capacity = self.capacity if self.capacity <= Q384_PROFILE.capacity else 0
        return dimension_plan(
            KernelSpec(self.name, inputs, output, lut_header=LUT_HEADER),
            family="d256",
            variant="d256_paired",
            sm=d256_layout(scan_capacity),
            inputs=_INPUTS,
            constants=(
                ("unsigned", "Heads", f"{self.heads}u"),
                ("unsigned", "Capacity", f"{self.capacity}u"),
                ("unsigned", "ScanCapacity", f"{scan_capacity}u"),
            ),
        )

    def build(self) -> Kernel:
        return build_attention(self.plan, _CSRC, _BLOCKS, block_constant="Capacity")


def build_d256_attention(*, heads: int = 16, capacity: int = 49152) -> Kernel:
    """Build a self-contained multi-TU D=256 Q384xKV1024 paired attention Kernel."""
    return D256AttentionOp(heads=heads, capacity=capacity).build()


@dataclass(frozen=True)
class D256SparseAttentionOp(PlannedAttentionOp):
    """Pure-C++ multi-TU D=256 Q768xK1024 (4-head grouped) top-p sparse paired attention."""

    heads: int = 16
    capacity: int = 49152
    score_scale: float = 1.0
    requested_p_dtype: str = "float16"

    @property
    def name(self) -> str:
        return "d256_sparse_attention"

    def build_plan(self) -> KernelPlan:
        validate_score_scale(self.score_scale)
        inputs, output = d256_sparse_ports(self.heads, self.capacity, requested_p_dtype=self.requested_p_dtype)
        q_pairs, score_cols = inputs[-2].shape[-2:]
        return dimension_plan(
            KernelSpec(self.name, inputs, output, lut_header=LUT_HEADER),
            family="d256",
            variant="d256_sparse_q768",
            sm=d256_layout(self.capacity),
            inputs=(*_INPUTS, "Scores", "RequestedP"),
            constants=(
                ("unsigned", "Heads", f"{self.heads}u"),
                ("unsigned", "Capacity", f"{self.capacity}u"),
                ("unsigned", "QPairs", f"{q_pairs}u"),
                ("unsigned", "ScoreCols", f"{score_cols}u"),
                ("float", "ScoreScale", f"{float(self.score_scale)!r}f"),
                ("bool", "RequestedPFp16", "true" if self.requested_p_dtype == "float16" else "false"),
            ),
        )

    def build(self) -> Kernel:
        return build_attention(self.plan, _CSRC, _BLOCKS, entry="sparse_entry.cpp", block_constant="Capacity")


def build_d256_sparse_attention(
    *,
    heads: int = 16,
    capacity: int = 49152,
    score_scale: float = 1.0,
    requested_p_dtype: str = "float16",
) -> Kernel:
    """Build a self-contained multi-TU D=256 Q768xK1024 sparse attention Kernel."""
    return D256SparseAttentionOp(
        heads=heads,
        capacity=capacity,
        score_scale=score_scale,
        requested_p_dtype=requested_p_dtype,
    ).build()
