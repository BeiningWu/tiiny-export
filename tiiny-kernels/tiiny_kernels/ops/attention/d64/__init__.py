"""Native pure-hardware D=64 Q384xKV1024 attention with fused VP QK-Norm and RoPE."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ....kernel_op import KernelPlan
from ....recipe import Kernel
from ....spec import KernelSpec, Port
from .._base import PlannedAttentionOp
from ..dim_layouts import d64_layout
from ..dim_plan import build_attention, dimension_plan
from ..profile import LUT_HEADER


_CSRC = Path(__file__).resolve().parent / "csrc"

D64_HEAD_DIM = 64
D64_MAX_CAPACITY = 2048


def validate_d64_geometry(heads: int, seq_len: int, capacity: int) -> None:
    if type(heads) is not int or not 0 < heads <= 64 or heads % 8:
        raise ValueError("heads must be a positive multiple of 8 up to 64")
    if type(capacity) is not int or not 0 < capacity <= D64_MAX_CAPACITY or capacity % 1024:
        raise ValueError(f"capacity must be a positive multiple of 1024 up to {D64_MAX_CAPACITY}")
    if type(seq_len) is not int or not 0 < seq_len <= capacity:
        raise ValueError(f"seq_len must be a positive integer <= capacity ({capacity})")


def d64_ports(heads: int, seq_len: int, capacity: int) -> tuple[tuple[Port, ...], Port]:
    """Unnormed FP16 Q/K/V (128C), mask (128C), and packed RoPE cos/sin (128C) -> FP16 O (128C)."""
    validate_d64_geometry(heads, seq_len, capacity)
    hidden_shape = (1, seq_len, heads * D64_HEAD_DIM)
    rope_shape = (1, seq_len, 2 * D64_HEAD_DIM)
    inputs = (
        Port(hidden_shape, "128C", (1, 1, 128)),
        Port(hidden_shape, "128C", (1, 1, 128)),
        Port(hidden_shape, "128C", (1, 1, 128)),
        Port((1, 1, 1, capacity), "128C", (1, 1, 1, 128)),
        Port(rope_shape, "128C", (1, 1, 128)),
    )
    return inputs, Port(hidden_shape, "128C", (1, 1, 128))


@dataclass(frozen=True)
class D64AttentionOp(PlannedAttentionOp):
    """Pure-hardware multi-TU D=64 Q384xKV1024 attention with fused VP QK-Norm and RoPE."""

    heads: int = 32
    seq_len: int = 1797
    capacity: int = D64_MAX_CAPACITY

    @property
    def name(self) -> str:
        return "d64_attention"

    def build_plan(self) -> KernelPlan:
        inputs, output = d64_ports(self.heads, self.seq_len, self.capacity)
        return dimension_plan(
            KernelSpec(self.name, inputs, output, lut_header=LUT_HEADER),
            family="d64",
            variant="d64_qknorm_rope",
            sm=d64_layout(),
            inputs=("Query", "Key", "Value", "Mask", "Rope"),
            constants=(
                ("unsigned", "Heads", f"{self.heads}u"),
                ("unsigned", "SeqLen", f"{self.seq_len}u"),
                ("unsigned", "Capacity", f"{self.capacity}u"),
            ),
        )

    def build(self) -> Kernel:
        return build_attention(self.plan, _CSRC, (("d64_block", "block.cpp"),))


def build_d64_attention(*, heads: int = 32, seq_len: int = 1797, capacity: int = D64_MAX_CAPACITY) -> Kernel:
    """Build a self-contained pure-hardware D=64 Q384xKV1024 attention Kernel with fused QK-Norm and RoPE."""
    return D64AttentionOp(heads=heads, seq_len=seq_len, capacity=capacity).build()
