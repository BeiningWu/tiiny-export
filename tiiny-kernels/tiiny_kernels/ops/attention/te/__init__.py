"""Two-core tiled attention with XH2 tensor-engine products and RVV online softmax."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ....kernel_op import KernelPlan
from ....recipe import Kernel
from ....xh2.resources import SmAllocation, SmLayout, sm_sequence
from .._base import PlannedAttentionOp
from ..online import online_plan
from ..profile import Q384_PROFILE, exponent_table


@dataclass(frozen=True)
class TeAttentionOp(PlannedAttentionOp):
    """Experimental FP16 TE dense attention operator for isolated validation."""

    heads: int = Q384_PROFILE.heads
    capacity: int = Q384_PROFILE.capacity

    @property
    def name(self) -> str:
        return "te_attention"

    def build_plan(self) -> KernelPlan:
        rows, width, workspace = 64, Q384_PROFILE.width, 64 * 1024
        score_bytes = rows * width * 2
        # Exp uses two additional 32-lane groups after the active score rows.
        # For a full tile this extends 128 bytes into the already packed query.
        sm = SmLayout(
            (
                SmAllocation("Scores", 0, score_bytes + 128, phases=("normalize",)),
                SmAllocation("Query", score_bytes, rows * width, phases=("pack_query",)),
                *sm_sequence(
                    score_bytes + rows * width,
                    ("kernel",),
                    ("Probability", rows * width),
                    ("PackedQuery", rows * width // 2),
                    ("PackedProbability", rows * width // 2),
                    ("Weight", width * 64),
                    ("Piece", rows * 64),
                    ("Bias", width * 2),
                ),
                SmAllocation("Accumulator", 56 * 1024, rows * 64),
                SmAllocation("RowSums", 60 * 1024, rows * 64, phases=("normalize",)),
                SmAllocation("RawValue", 60 * 1024, 64 * width, phases=("value",)),
                SmAllocation("Output", 0, score_bytes, phases=("store",)),
                SmAllocation("Workspace", 96 * 1024, workspace),
            ),
            completed_before=(("pack_query", "normalize"), ("normalize", "value"), ("value", "store")),
            limit_bytes=256 * 1024,
        )
        return online_plan(
            self.name,
            self.heads,
            self.capacity,
            parallel_heads=2,
            rows=rows,
            sm=sm,
            variant="te",
            namespace="tiles",
            constants=(("unsigned", "WorkspaceBytes", f"{workspace}u"),),
            lut=True,
        )

    def build(self) -> Kernel:
        return self.from_file(Path(__file__).with_name("attention.cpp"), lut=exponent_table(), op_kind="attention")


def te_attention(*, heads: int = Q384_PROFILE.heads, capacity: int = Q384_PROFILE.capacity) -> Kernel:
    """Experimental FP16 kernel for isolated validation, excluded from model export."""
    return TeAttentionOp(heads=heads, capacity=capacity).build()
