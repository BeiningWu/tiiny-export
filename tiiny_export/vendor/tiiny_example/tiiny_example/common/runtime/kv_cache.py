"""Physical cache contracts for Craft attention inputs and their shared write position."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


VALUE_GROUP = 64


def split_cache_inputs(inputs: list) -> tuple[list, list]:
    """Split fused attention arguments into request tensors and persistent layer buffers."""
    names = [name for name, _ in inputs]
    if not any(name.startswith(("k_cache_", "v_cache_", "v_tail_")) for name in names):
        # Legacy fused HMMs exposed anonymous K/V pairs between hidden and the two lengths.
        # Their V cache cannot be continued safely by a kernel with a separate tail.
        if (
            len(inputs) >= 5
            and names == [f"arg{i}" for i in range(len(inputs))]
            and all(spec["dtype"] == "int32" and spec["shape"] == [1] for _, spec in inputs[-2:])
            and all(spec["dtype"] == "int8" and len(spec["shape"]) == 4 for _, spec in inputs[1:-2])
        ):
            raise ValueError("Legacy packed KV cache without an FP16 tail. Rebuild both prefill and decode")
        return inputs, []
    if names[:3] != ["hidden", "valid", "current"]:
        raise ValueError("Fused KV caches require hidden, valid and current request inputs")
    if any(spec["dtype"] != "int32" or tuple(spec["shape"]) != (1,) for _, spec in inputs[1:3]):
        raise ValueError("Fused KV lengths must each contain one int32")
    start = 4 if names[3:4] == ["attention_mask"] else 3
    caches = inputs[start:]
    packed = "v_tail_0" in names
    roles = ("k_cache", "v_cache", "v_tail") if packed else ("k_cache", "v_cache")
    if not caches or len(caches) % len(roles):
        raise ValueError("Incomplete fused KV cache ports")
    for index, (name, spec) in enumerate(caches):
        layer, slot = divmod(index, len(roles))
        if name != f"{roles[slot]}_{layer}":
            raise ValueError(f"Unexpected KV cache order at {name}")
        shape = tuple(spec["shape"])
        key_shape = tuple(caches[index - slot][1]["shape"])
        if len(shape) != 4 or shape[0] != 1 or any(dim <= 0 for dim in shape):
            raise ValueError(f"Invalid cache shape for {name}")
        if slot == 2:
            expected = (1, key_shape[1], VALUE_GROUP, key_shape[3])
            if shape != expected or spec.get("role") != "v_tail" or spec["dtype"] != "float16" or spec.get("packing"):
                raise ValueError(f"{name} requires an unpacked FP16 tail of shape {expected}")
        elif shape != key_shape or shape[2] != caches[0][1]["shape"][2]:
            raise ValueError(f"Inconsistent KV cache shape for {name}")
        elif packed:
            axis = 3 - slot
            if (
                spec.get("role") != ("k", "v")[slot]
                or spec["dtype"] != "int8"
                or spec.get("pack_axis") != axis
                or spec.get("packing") != {"axis": axis}
                or shape[axis] % VALUE_GROUP
            ):
                raise ValueError(f"Invalid HMFP8 storage or packing axis for {name}")
        elif spec["dtype"] != "float16" or spec.get("packing"):
            raise ValueError("HMFP8 caches require a shared FP16 value tail for every layer")
    return inputs[:start], caches


def cache_identity(name: str, index: int) -> str:
    """Compare native per-layer pairs with named FP16 buffers from a fused peer."""
    if name in ("key", "value"):
        return f"{name[0]}_cache_{index // 2}"
    return name


def _as_int32_scalar_array(value: Any) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return value
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


@dataclass
class CachePosition:
    """A single open value group is shared by prefill and decode. Commit only after sync."""

    capacity: int
    length: int | None = None
    pending: int | None = None

    def begin(self, valid: Any, current: Any, bucket: int) -> None:
        if self.pending is not None:
            raise RuntimeError("Sync the outstanding KV cache write before appending")
        if self.length is None:
            raise RuntimeError("Reset or bind the KV cache before appending")
        arrays = tuple(_as_int32_scalar_array(v) for v in (valid, current))
        for value in arrays:
            if value.shape != (1,) or value.dtype != np.int32:
                raise ValueError("valid and current must each contain one int32")
        past, count = int(arrays[0][0]), int(arrays[1][0])
        if not 0 <= past <= self.length:
            raise ValueError(f"Cache position {past} is outside the committed prefix [0, {self.length}]")
        if past < self.length and past % VALUE_GROUP:
            raise ValueError(f"KV cache rollback requires a multiple of {VALUE_GROUP}, got {past}")
        if not 1 <= count <= bucket or past + count > self.capacity:
            raise ValueError(
                f"Invalid append of {count} tokens at {past} for bucket {bucket} and capacity {self.capacity}"
            )
        self.pending = past + count

    def finish(self, success: bool) -> None:
        # A failed launch may have overwritten the previous tail or a sealed group.
        self.length = self.pending if success else None
        self.pending = None
