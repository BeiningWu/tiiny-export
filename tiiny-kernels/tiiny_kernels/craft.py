"""Optional Craft operations for native stages adjacent to explicit XH2 kernels.

The operators carry physical storage constraints through ordinary Craft forwards.
The standalone Python DSL and C++ builder do not require Craft.
"""

from __future__ import annotations

from tiiny_craft import Tensor
from tiiny_craft.runtime.dispatch import operation, register


def _check_axis(axis, rank):
    if type(axis) is not int or not 0 <= axis < rank:
        raise ValueError(f"sharding axis must be in [0, {rank})")


def _lower_shard(value, *, axis):
    from mlir_hmcc import ir
    from mlir_hmcc.dialects import hmint

    _check_axis(axis, value.type.rank)
    hmint.register_dialect(ir.Context.current)
    return hmint.PseudoOp([value.type], [value], cycles=1, layout_str="", sharding_axis=axis).result


@operation(_lower_shard)
def shard(value: Tensor, *, axis: int) -> Tensor:
    """Constrain the physical sharding axis without changing the logical tensor."""
    ...


@register(shard)
def _torch_shard(_, value, *, axis):
    _check_axis(axis, value.ndim)
    return value


def _check_cache(new, cache, axis, floor64):
    if type(axis) is not int or axis not in (2, 3) or type(floor64) is not bool:
        raise ValueError("packed_kv_cache requires bfp_axis 2 or 3 and a boolean floor64")
    if (
        len(new) != 4
        or len(cache) != 4
        or new[:2] != cache[:2]
        or new[3] != cache[3]
        or not 0 < new[2] <= cache[2]
        or new[axis] % 64
        or cache[axis] % 64
    ):
        raise ValueError("packed_kv_cache requires compatible BHSD tensors and a 64-aligned packing axis")


def _lower_cache(new, cache, *, valid_length, current_length, bfp_axis, floor64=False):
    from mlir_hmcc import ir
    from mlir_hmcc.dialects import xh2

    from .xh2.sdk import hmfp8_axis

    for value in (new, cache):
        if value.type.element_type != ir.IntegerType.get_signed(8) or value.type.encoding != ir.Attribute.parse(
            "#hmcc<ti pack=g32e8>"
        ):
            raise ValueError("packed_kv_cache expects two HMFP8 tensors")
        if hmfp8_axis(value) != bfp_axis:
            raise ValueError("packed_kv_cache packing axis does not match both operands")
    for length in (valid_length, current_length):
        if length.type != ir.RankedTensorType.get((1,), ir.IntegerType.get_signed(32)):
            raise ValueError("packed_kv_cache expects two int32 length tensors of shape (1,)")
    _check_cache(tuple(new.type.shape), tuple(cache.type.shape), bfp_axis, floor64)
    options = {"bfp_axis": bfp_axis}
    if floor64:
        options["old_cache_len_type"] = xh2.KvCacheOldCacheLenType.Floor64
    return xh2.KvCacheOp(cache.type, new, current_length, cache, valid_length, 2, **options).result


@operation(_lower_cache)
def packed_kv_cache(
    new: Tensor,
    cache: Tensor,
    *,
    valid_length: Tensor,
    current_length: Tensor,
    bfp_axis: int,
    floor64: bool = False,
) -> Tensor:
    """Append already packed K (axis 3) or V (axis 2) to a writable BHSD cache.

    floor64 rounds the starting token down to a 64-token boundary. The caller
    must supply any overwritten prefix again and bound lengths to storage.
    """
    ...


@register(packed_kv_cache)
def _torch_cache(_, new, cache, *, valid_length, current_length, bfp_axis, floor64=False):
    import torch

    _check_cache(new.shape, cache.shape, bfp_axis, floor64)
    if any(x.shape != (1,) or x.dtype != torch.int32 for x in (valid_length, current_length)):
        raise ValueError("packed_kv_cache expects two int32 length tensors of shape (1,)")
    start = int(valid_length.item())
    count = int(current_length.item())
    if floor64:
        start = (start // 64) * 64
    if start < 0 or count < 0 or start + count > cache.shape[2] or count > new.shape[2]:
        raise ValueError(
            f"packed_kv_cache bounds out of range: start={start}, count={count}, "
            f"new={tuple(new.shape)}, cache={tuple(cache.shape)}"
        )
    if count:
        cache[:, :, start : start + count, :].copy_(new[:, :, :count, :])
    return cache
