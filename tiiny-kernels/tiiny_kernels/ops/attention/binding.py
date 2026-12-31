"""Bind precompiled attention bundles via each operator's KernelOp.bind contract."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from ...xh2.bundle import inspect_bundle, sha
from ...xh2.craft import bind
from ._base import LutAttentionOp
from .cross128 import CROSS128_HEAD_DIM, CROSS128_KV_LENGTH, CROSS128_MAX_Q_CAPACITY, Cross128AttentionOp
from .d64 import D64_HEAD_DIM, D64AttentionOp
from .d256 import D256_MAX_CAPACITY, D256AttentionOp, D256SparseAttentionOp
from .profile import LUT_SHA256, MAX_CAPACITY, Q384_PROFILE, AttentionProfile, attention_ports
from .rvv import RvvAttentionOp
from .sparse import SparseAttentionOp, SplitKvSparseAttentionOp
from .tiled import TiledAttentionOp


def _require_attention_lut(directory: Path, name: str) -> None:
    lut = directory / "lut.npy"
    if not lut.exists() or sha(lut) != LUT_SHA256:
        raise ValueError(f"Missing or mismatched attention LUT for {name}")


def _bind_profile(op: LutAttentionOp, directory: str | Path, reference, *, name: str | None = None):
    """These profile APIs select a precompiled schedule by geometry, including optional tail handling."""
    path = Path(directory).resolve()
    op.validate_bundle(path)
    if (path / "model.json").is_file():
        actual = inspect_bundle(path).name
        if actual is not None and actual != op.name:
            raise ValueError(f"Expected attention profile {op.name!r}, got {actual!r}")
    return bind(path, kernel=op.spec(), reference=reference, name=name)


def flash_attention(
    directory: str | Path,
    *,
    reference,
    heads: int,
    width: int,
    capacity: int,
    tiles: tuple[int, int],
    head_tile: int | None,
    kv_precision: str,
    q_capacity: int | None = None,
):
    """Bind dense prescaled attention with a broadcast mask and active query/key lengths."""
    if q_capacity is not None:
        if width != Q384_PROFILE.width or kv_precision != "hmfp8" or tiles != (384, 1024) or head_tile != 4:
            raise ValueError(
                f"Expected Q384 HMFP8 profile for rectangular flash_attention, got width={width}, "
                f"tiles={tiles}, head_tile={head_tile}, kv_precision={kv_precision}"
            )
        op = TiledAttentionOp(heads=heads, capacity=capacity, q_capacity=q_capacity)
        return _bind_profile(op, directory, reference, name="flash_attention")
    requested = AttentionProfile(heads, width, capacity, tiles, head_tile, kv_precision)
    expected = replace(Q384_PROFILE, heads=heads, capacity=capacity)
    if requested != expected:
        raise ValueError(f"Expected Q384 {expected}, got {requested}")
    attention_ports(full_sequence=True, heads=heads, capacity=capacity)
    resolved = Path(directory).resolve()
    if (resolved / "lut.npy").exists():
        return _bind_profile(
            TiledAttentionOp(heads=heads, capacity=capacity), resolved, reference, name="flash_attention"
        )
    if heads % 8:
        raise ValueError("rvv_attention requires heads divisible by 8")
    return RvvAttentionOp(heads=heads, capacity=capacity).bind(resolved, reference=reference)


def sparse_attention(
    directory: str | Path,
    *,
    reference=None,
    heads: int,
    width: int,
    capacity: int,
    kv_precision: str = "hmfp8",
    requested_p_dtype: str = "float32",
):
    """Bind precompiled Q768 x K1024 (4-head grouped) sparse attention as an ExternalStage."""
    if width != Q384_PROFILE.width or kv_precision != "hmfp8" or not 0 < capacity <= MAX_CAPACITY:
        raise ValueError(f"Unsupported sparse attention geometry: heads={heads}, width={width}, capacity={capacity}")
    op = SparseAttentionOp(heads=heads, capacity=capacity, requested_p_dtype=requested_p_dtype)
    return _bind_profile(op, directory, reference)


def d256_attention(
    directory: str | Path,
    *,
    reference=None,
    heads: int,
    width: int,
    capacity: int,
    kv_precision: str = "hmfp8",
):
    """Bind precompiled D=256 Q384xKV1024 paired deferred-norm attention as an ExternalStage."""
    if width != 256 or kv_precision != "hmfp8" or not 0 < capacity <= D256_MAX_CAPACITY:
        raise ValueError(f"Unsupported D=256 attention geometry: heads={heads}, width={width}, capacity={capacity}")
    return D256AttentionOp(heads=heads, capacity=capacity).bind(directory, reference=reference)


def d256_sparse_attention(
    directory: str | Path,
    *,
    reference=None,
    heads: int,
    width: int,
    capacity: int,
    kv_precision: str = "hmfp8",
    requested_p_dtype: str = "float16",
):
    """Bind precompiled D=256 Q768xK1024 (4-head grouped) top-p sparse attention as an ExternalStage."""
    if width != 256 or kv_precision != "hmfp8" or not 0 < capacity <= D256_MAX_CAPACITY:
        raise ValueError(
            f"Unsupported D=256 sparse attention geometry: heads={heads}, width={width}, capacity={capacity}"
        )
    op = D256SparseAttentionOp(heads=heads, capacity=capacity, requested_p_dtype=requested_p_dtype)
    return op.bind(directory, reference=reference)


def cross128_attention(
    directory: str | Path,
    *,
    reference=None,
    heads: int,
    width: int,
    q_capacity: int,
    kv_length: int = CROSS128_KV_LENGTH,
    kv_precision: str = "hmfp8",
):
    """Bind precompiled resident-KV D=128 Q384xKV1024 cross-attention as an ExternalStage."""
    if (
        width != CROSS128_HEAD_DIM
        or kv_length != CROSS128_KV_LENGTH
        or kv_precision != "hmfp8"
        or not 0 < q_capacity <= CROSS128_MAX_Q_CAPACITY
    ):
        raise ValueError(
            f"Unsupported cross128 attention geometry: heads={heads}, width={width}, "
            f"q_capacity={q_capacity}, kv_length={kv_length}"
        )
    op = Cross128AttentionOp(heads=heads, q_capacity=q_capacity, kv_length=kv_length)
    return op.bind(directory, reference=reference)


def d64_attention(
    directory: str | Path,
    *,
    reference=None,
    heads: int,
    width: int,
    seq_len: int,
    capacity: int,
    kv_precision: str = "hmfp8",
):
    """Bind precompiled D=64 Q384xKV1024 pure-hardware attention (fused QK-Norm & RoPE) as an ExternalStage."""
    if width != D64_HEAD_DIM or kv_precision != "hmfp8":
        raise ValueError(
            f"Unsupported D=64 attention geometry: heads={heads}, width={width}, "
            f"seq_len={seq_len}, capacity={capacity}, kv_precision={kv_precision}"
        )
    return D64AttentionOp(heads=heads, seq_len=seq_len, capacity=capacity).bind(directory, reference=reference)


def split_kv_flash_attention(
    directory: str | Path,
    *,
    reference=None,
    heads: int,
    width: int,
    q_capacity: int,
    prefix_capacity: int,
    cur_capacity: int,
    kv_heads: int | None = None,
    kv_precision: str = "hmfp8",
):
    """Bind precompiled split prefix+current KV tiled attention as an ExternalStage."""
    if width != Q384_PROFILE.width or kv_precision != "hmfp8":
        raise ValueError(
            f"Unsupported split KV attention geometry: heads={heads}, width={width}, kv_precision={kv_precision}"
        )
    op = TiledAttentionOp(
        heads=heads,
        kv_heads=kv_heads,
        q_capacity=q_capacity,
        prefix_capacity=prefix_capacity,
        capacity=cur_capacity,
    )
    return _bind_profile(op, directory, reference)


def split_kv_sparse_attention(
    directory: str | Path,
    *,
    reference=None,
    heads: int,
    width: int,
    q_capacity: int,
    prefix_capacity: int,
    cur_capacity: int,
    kv_heads: int | None = None,
    kv_precision: str = "hmfp8",
    requested_p_dtype: str = "float16",
):
    """Bind precompiled split prefix+current KV Q768 x K1024 (4-head grouped) sparse attention as an ExternalStage."""
    if width != Q384_PROFILE.width or kv_precision != "hmfp8":
        raise ValueError(
            f"Unsupported split KV sparse attention geometry: heads={heads}, width={width}, kv_precision={kv_precision}"
        )
    op = SplitKvSparseAttentionOp(
        heads=heads,
        kv_heads=kv_heads,
        q_capacity=q_capacity,
        prefix_capacity=prefix_capacity,
        cur_capacity=cur_capacity,
        requested_p_dtype=requested_p_dtype,
    )
    return _bind_profile(op, directory, reference)
