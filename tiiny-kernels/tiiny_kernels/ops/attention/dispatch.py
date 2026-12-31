"""Unified attention operator selector dispatching geometry/mode flags to concrete KernelOps."""

from __future__ import annotations

from ..base import KernelOp
from .cross128 import CROSS128_KV_LENGTH, Cross128AttentionOp
from .d64 import D64AttentionOp
from .d256 import D256AttentionOp, D256SparseAttentionOp
from .sparse import SparseAttentionOp, SplitKvSparseAttentionOp
from .tiled import TiledAttentionOp


def select_attention_op(
    *,
    heads: int,
    head_dim: int,
    capacity: int | None = None,
    q_capacity: int | None = None,
    kv_capacity: int | None = None,
    prefix_capacity: int | None = None,
    kv_heads: int | None = None,
    seq_len: int | None = None,
    sparse: bool = False,
    cross: bool = False,
    fused_qknorm_rope: bool = True,
    short_tail: bool = True,
    trim_mask_tail: bool = False,
    skip_prefix_tail_zero: bool = False,
    requested_p_dtype: str = "float32",
    score_scale: float = 1.0,
) -> KernelOp:
    """Select and validate the concrete attention KernelOp for the requested geometry and mode."""
    if head_dim == 64:
        if sparse or cross or prefix_capacity is not None:
            raise ValueError("D=64 attention only supports dense self-attention")
        if not fused_qknorm_rope:
            raise ValueError("D=64 attention requires fused_qknorm_rope=True")
        if seq_len is None or capacity is None:
            raise ValueError("D=64 attention requires both seq_len and capacity")
        return D64AttentionOp(heads=heads, seq_len=seq_len, capacity=capacity)

    if head_dim == 128 and cross:
        if sparse or prefix_capacity is not None:
            raise ValueError("cross128 attention does not support sparse or split-KV modes")
        if q_capacity is None:
            raise ValueError("cross128 attention requires q_capacity")
        kv_len = CROSS128_KV_LENGTH if kv_capacity is None else kv_capacity
        return Cross128AttentionOp(heads=heads, q_capacity=q_capacity, kv_length=kv_len)

    if head_dim == 256:
        if cross or prefix_capacity is not None or q_capacity is not None:
            raise ValueError("D=256 attention only supports square self-attention")
        eff_cap = capacity if capacity is not None else kv_capacity
        if eff_cap is None:
            raise ValueError("D=256 attention requires capacity")
        if sparse:
            return D256SparseAttentionOp(
                heads=heads,
                capacity=eff_cap,
                score_scale=score_scale,
                requested_p_dtype=requested_p_dtype,
            )
        return D256AttentionOp(heads=heads, capacity=eff_cap)

    if head_dim == 128:
        if prefix_capacity is not None:
            eff_cur = kv_capacity if kv_capacity is not None else capacity
            if q_capacity is None or eff_cur is None:
                raise ValueError("split-KV attention requires q_capacity, prefix_capacity, and cur/kv capacity")
            if sparse:
                return SplitKvSparseAttentionOp(
                    heads=heads,
                    kv_heads=kv_heads,
                    q_capacity=q_capacity,
                    prefix_capacity=prefix_capacity,
                    cur_capacity=eff_cur,
                    short_tail=short_tail,
                    score_scale=score_scale,
                    requested_p_dtype=requested_p_dtype,
                    skip_prefix_tail_zero=skip_prefix_tail_zero,
                )
            return TiledAttentionOp(
                heads=heads,
                kv_heads=kv_heads,
                q_capacity=q_capacity,
                prefix_capacity=prefix_capacity,
                capacity=eff_cur,
                short_tail=short_tail,
                skip_prefix_tail_zero=skip_prefix_tail_zero,
            )
        eff_cap = kv_capacity if kv_capacity is not None else capacity
        if eff_cap is None:
            raise ValueError("D=128 attention requires capacity")
        if sparse:
            if q_capacity is not None:
                raise ValueError("sparse attention currently requires square q/kv capacity")
            return SparseAttentionOp(
                heads=heads,
                capacity=eff_cap,
                short_tail=short_tail,
                score_scale=score_scale,
                requested_p_dtype=requested_p_dtype,
            )
        return TiledAttentionOp(
            heads=heads,
            capacity=eff_cap,
            q_capacity=q_capacity,
            short_tail=short_tail,
            trim_mask_tail=trim_mask_tail,
        )

    raise ValueError(f"Unsupported attention head_dim={head_dim} (supported: 64, 128, 256)")


def try_select_attention_op(**kwargs) -> KernelOp | None:
    """Return a validated attention KernelOp, or None when the geometry/mode is unsupported."""
    try:
        return select_attention_op(**kwargs)
    except (TypeError, ValueError):
        return None


__all__ = ["select_attention_op", "try_select_attention_op"]
