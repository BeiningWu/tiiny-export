"""Native resident-KV D=128 Q384xKV1024 cross-attention (pure C++, multi-TU)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ....kernel_op import KernelPlan
from ....recipe import Kernel
from ....spec import KernelSpec, Port
from .._base import PlannedAttentionOp
from ..dim_layouts import cross128_layout
from ..dim_plan import build_attention, dimension_plan
from ..profile import LUT_HEADER


_CSRC = Path(__file__).resolve().parent / "csrc"

CROSS128_KV_LENGTH = 1024
CROSS128_HEAD_DIM = 128
CROSS128_MAX_Q_CAPACITY = 65536


def validate_cross128_geometry(heads: int, q_capacity: int, kv_length: int = CROSS128_KV_LENGTH) -> None:
    if type(heads) is not int or not 0 < heads <= 64 or heads % 8:
        raise ValueError("heads must be a positive multiple of 8 up to 64")
    if type(q_capacity) is not int or not 0 < q_capacity <= CROSS128_MAX_Q_CAPACITY or q_capacity % 384:
        raise ValueError(f"q_capacity must be a positive multiple of 384 up to {CROSS128_MAX_Q_CAPACITY}")
    if type(kv_length) is not int or kv_length != CROSS128_KV_LENGTH:
        raise ValueError(f"kv_length must be {CROSS128_KV_LENGTH}, got {kv_length}")


def cross128_ports(
    heads: int,
    q_capacity: int,
    kv_length: int = CROSS128_KV_LENGTH,
) -> tuple[tuple[Port, ...], Port]:
    """Prescaled FP16 Q (16W32C), G32E8 static K/V (256W), mask (128C), and active Q length -> FP16 O (128C)."""
    validate_cross128_geometry(heads, q_capacity, kv_length)
    q_shape = (1, heads, q_capacity, CROSS128_HEAD_DIM)
    kv_shape = (1, heads, kv_length, CROSS128_HEAD_DIM)

    def packed(axis: int) -> Port:
        strides = (0, kv_length * CROSS128_HEAD_DIM, 1, kv_length)
        return Port(kv_shape, "256W", (1, 1, 256, 1), dtype="int8", axis=axis, strides=strides)

    inputs = (
        Port(q_shape, "16W32C", (1, 1, 16, 32)),
        packed(axis=3),
        packed(axis=2),
        Port((1, 1, 1, kv_length), "128C", (1, 1, 1, 128)),
        Port((1,), "64C", (64,), "int32"),
    )
    return inputs, Port(q_shape, "128C", (1, 1, 1, 128))


@dataclass(frozen=True)
class Cross128AttentionOp(PlannedAttentionOp):
    """Pure-C++ multi-TU resident-KV D=128 Q384xKV1024 cross-attention."""

    heads: int = 32
    q_capacity: int = 49152
    kv_length: int = CROSS128_KV_LENGTH

    @property
    def name(self) -> str:
        return "cross128_attention"

    def build_plan(self) -> KernelPlan:
        inputs, output = cross128_ports(self.heads, self.q_capacity, self.kv_length)
        return dimension_plan(
            KernelSpec(self.name, inputs, output, lut_header=LUT_HEADER),
            family="cross128",
            variant="cross128_resident_kv",
            sm=cross128_layout(),
            inputs=("Query", "Key", "Value", "Mask", "ActiveTokens"),
            constants=(
                ("unsigned", "Heads", f"{self.heads}u"),
                ("unsigned", "QCapacity", f"{self.q_capacity}u"),
                ("unsigned", "KVLength", f"{self.kv_length}u"),
            ),
        )

    def build(self) -> Kernel:
        return build_attention(self.plan, _CSRC, (("cross128_kernel", "kernel.cpp"),), block_constant="KVLength")


def build_cross128_attention(
    *,
    heads: int = 32,
    q_capacity: int = 49152,
    kv_length: int = CROSS128_KV_LENGTH,
) -> Kernel:
    """Build a self-contained multi-TU resident-KV D=128 Q384xKV1024 cross-attention Kernel."""
    return Cross128AttentionOp(heads=heads, q_capacity=q_capacity, kv_length=kv_length).build()
