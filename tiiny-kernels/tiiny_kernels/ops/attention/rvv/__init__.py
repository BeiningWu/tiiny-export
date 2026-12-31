"""Independent two-core XH2 RVV attention for validating the dense attention ABI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ....kernel_op import KernelPlan, PlannedKernelOp
from ....recipe import Kernel
from ....xh2.resources import SmLayout, sm_sequence
from .._base import AttentionOp
from ..online import online_plan
from ..profile import Q384_PROFILE


@dataclass(frozen=True)
class RvvAttentionOp(AttentionOp, PlannedKernelOp):
    """Self-contained RVV dense attention reference operator."""

    heads: int = Q384_PROFILE.heads
    capacity: int = Q384_PROFILE.capacity

    @property
    def name(self) -> str:
        return "rvv_attention"

    def build_plan(self) -> KernelPlan:
        rows, page, lanes, width = 64, 256, 64, Q384_PROFILE.width
        sm = SmLayout(
            sm_sequence(
                0,
                ("kernel",),
                ("Output", rows * width * 2),
                ("Query", rows * width * 2),
                ("Mask", page * 2),
                ("RawKey", page * width),
                ("RawValue", page * width),
                ("Key", width * lanes * 4),
                ("Value", width * lanes * 4),
                ("Accumulator", rows * width * 4),
            ),
            limit_bytes=256 * 1024,
        )
        return online_plan(
            self.name,
            self.heads,
            self.capacity,
            parallel_heads=8,
            rows=rows,
            sm=sm,
            variant="rvv",
            namespace="streaming",
            constants=(("int", "Page", str(page)), ("int", "Lanes", str(lanes))),
        )

    def build(self) -> Kernel:
        return self.from_file(Path(__file__).with_name("attention.cpp"), op_kind="attention")


def rvv_attention(*, heads: int = Q384_PROFILE.heads, capacity: int = Q384_PROFILE.capacity) -> Kernel:
    """Compile without command snapshots, device dependencies or a lookup table."""
    return RvvAttentionOp(heads=heads, capacity=capacity).build()
