"""Native Q768 x K1024 (head_group = 4) sparse paired-deferred attention kernel."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from ....kernel_op import KernelPlan
from ....recipe import Kernel
from ....spec import KernelSpec
from .._base import PlannedAttentionOp
from ..profile import (
    LUT_HEADER,
    Q384_PROFILE,
    sparse_ports,
    split_kv_sparse_ports,
)
from ..window_plan import build_window, window_plan


_ROOT = Path(__file__).resolve().parent
# Optional legacy constant matching HMCC GroupedQAttention's extra 1/sqrt(128) factor on prescaled q_mean.
HMCC_ROUTER_SCALE = 1.0 / math.sqrt(Q384_PROFILE.width)


@dataclass(frozen=True)
class SparseAttentionOp(PlannedAttentionOp):
    """Q768 x K1024 (4-head grouped) top-p sparse attention built on the unified Q384/Q128 block library."""

    heads: int = Q384_PROFILE.heads
    capacity: int = Q384_PROFILE.capacity
    short_tail: bool = True
    score_scale: float = 1.0
    requested_p_dtype: str = "float32"

    @property
    def name(self) -> str:
        return "sparse_attention"

    def build_plan(self) -> KernelPlan:
        inputs, output = sparse_ports(self.heads, self.capacity, requested_p_dtype=self.requested_p_dtype)
        return window_plan(
            KernelSpec(self.name, inputs, output, lut_header=LUT_HEADER),
            variant="sparse_q768",
            short_tail=self.short_tail,
            sparse=True,
            score_scale=self.score_scale,
        )

    def build(self) -> Kernel:
        return build_window(self.plan, _ROOT / "entry.cpp")


@dataclass(frozen=True)
class SplitKvSparseAttentionOp(PlannedAttentionOp):
    """Split prefix+current KV Q768 x K1024 (4-head grouped) top-p sparse attention."""

    heads: int = 32
    kv_heads: int | None = None
    q_capacity: int = 16896
    prefix_capacity: int = 17408
    cur_capacity: int = 17408
    short_tail: bool = True
    score_scale: float = 1.0
    requested_p_dtype: str = "float16"
    skip_prefix_tail_zero: bool = True

    @property
    def name(self) -> str:
        return "split_kv_sparse_attention"

    def build_plan(self) -> KernelPlan:
        inputs, output = split_kv_sparse_ports(
            self.heads,
            self.q_capacity,
            self.prefix_capacity,
            self.cur_capacity,
            kv_heads=self.kv_heads,
            requested_p_dtype=self.requested_p_dtype,
        )
        return window_plan(
            KernelSpec(self.name, inputs, output, lut_header=LUT_HEADER),
            variant="split_kv_sparse_q768",
            short_tail=self.short_tail,
            sparse=True,
            score_scale=self.score_scale,
            split_kv=True,
            skip_prefix_tail_zero=self.skip_prefix_tail_zero,
        )

    def build(self) -> Kernel:
        return build_window(self.plan, _ROOT / "entry.cpp", split_kv=True)


def build_sparse_attention(
    *,
    heads: int = Q384_PROFILE.heads,
    capacity: int = Q384_PROFILE.capacity,
    short_tail: bool = True,
    score_scale: float = 1.0,
    requested_p_dtype: str = "float32",
) -> Kernel:
    """Build a self-contained multi-TU Q768 x K1024 sparse attention Kernel directly from package sources."""
    return SparseAttentionOp(
        heads=heads,
        capacity=capacity,
        short_tail=short_tail,
        score_scale=score_scale,
        requested_p_dtype=requested_p_dtype,
    ).build()


def build_split_kv_sparse_attention(
    *,
    heads: int,
    q_capacity: int,
    prefix_capacity: int,
    cur_capacity: int,
    kv_heads: int | None = None,
    short_tail: bool = True,
    score_scale: float = 1.0,
    requested_p_dtype: str = "float16",
    skip_prefix_tail_zero: bool = True,
) -> Kernel:
    """Build a split prefix+current KV Q768 x K1024 (4-head grouped) top-p sparse attention Kernel."""
    return SplitKvSparseAttentionOp(
        heads=heads,
        kv_heads=kv_heads,
        q_capacity=q_capacity,
        prefix_capacity=prefix_capacity,
        cur_capacity=cur_capacity,
        short_tail=short_tail,
        score_scale=score_scale,
        requested_p_dtype=requested_p_dtype,
        skip_prefix_tail_zero=skip_prefix_tail_zero,
    ).build()
