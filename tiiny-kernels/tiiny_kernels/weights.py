"""Logical projection weights, independent of device layouts and graph bindings."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Literal


if TYPE_CHECKING:
    import numpy as np


@dataclass(frozen=True)
class SSFP:
    """Signed group-64 minmax quantization with FP16 scales and ties-to-even rounding."""

    bits: int = 8
    group_axis: ClassVar[int] = -1
    group_size: ClassVar[int] = 64
    mantissa_dtype: ClassVar[str] = "int8"
    scale_dtype: ClassVar[str] = "float16"

    def __post_init__(self) -> None:
        if type(self.bits) is not int or not 4 <= self.bits <= 8:
            raise ValueError("SSFP requires an integer bit width from 4 through 8")

    def to_dict(self) -> dict:
        return dict(
            format="ssfp",
            bits=self.bits,
            group_axis=self.group_axis,
            group_size=self.group_size,
            mantissa_dtype=self.mantissa_dtype,
            scale_dtype=self.scale_dtype,
            rounding="rne",
        )


@dataclass(frozen=True)
class WeightSpec:
    """One [N,K] projection or [E,N,K] expert table before any hardware sharding."""

    kind: Literal["linear", "experts"]
    shape: tuple[int, ...]
    quant: SSFP

    def __post_init__(self) -> None:
        if self.kind not in ("linear", "experts"):
            raise ValueError(f"Unsupported weight kind {self.kind!r}")
        if not isinstance(self.quant, SSFP):
            raise TypeError("Expected an SSFP quantization specification")
        shape = tuple(self.shape)
        rank = 2 if self.kind == "linear" else 3
        if len(shape) != rank or any(type(dim) is not int or dim <= 0 for dim in shape):
            raise ValueError(f"{self.kind} weights require {rank} positive integer dimensions")
        if shape[self.quant.group_axis] % self.quant.group_size:
            raise ValueError(f"SSFP requires K divisible by {self.quant.group_size}")
        object.__setattr__(self, "shape", shape)

    @classmethod
    def linear(cls, in_features: int, out_features: int, *, bits: int = 8) -> WeightSpec:
        """Describe an SSFP projection without selecting a device implementation."""
        return cls("linear", (out_features, in_features), SSFP(bits))

    @property
    def experts(self) -> int | None:
        return self.shape[0] if self.kind == "experts" else None

    @property
    def mantissa_shape(self) -> tuple[int, ...]:
        *batch, width, depth = self.shape
        group = self.quant.group_size
        return (*batch, depth // group, group, width)

    @property
    def scale_shape(self) -> tuple[int, ...]:
        *batch, width, depth = self.shape
        return (*batch, depth // self.quant.group_size, 1, width)

    def to_dict(self) -> dict:
        return dict(kind=self.kind, shape=list(self.shape), quant=self.quant.to_dict())

    def quantize_linear(self, value: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Convert FP16/FP32 [N,K] to unpacked INT8 mantissas and FP16 scales."""
        import numpy as np

        if self.kind != "linear":
            raise ValueError("Use the quantized planes for expert tables")
        if not isinstance(value, np.ndarray) or value.dtype not in (np.float16, np.float32):
            raise TypeError("Expected FP16/FP32 NumPy weights")
        if value.shape != self.shape:
            raise ValueError(f"Expected logical weight shape {self.shape}, got {value.shape}")
        if not np.isfinite(value).all():
            raise ValueError("SSFP weights must be finite")

        # Quantize each K group against its rounded FP16 scale, as in Craft's SSFPLinear.
        groups = value.astype(np.float32).reshape(self.shape[0], -1, self.quant.group_size)
        low, high = groups.min(axis=-1), groups.max(axis=-1)
        qmin = -(1 << (self.quant.bits - 1))
        qmax = -qmin - 1
        with np.errstate(over="ignore", under="ignore"):
            scales = np.maximum(low / qmin, np.abs(high / qmax)).astype(np.float16)
        scales[(low == 0) & (high == 0)] = 1
        if not np.isfinite(scales).all():
            raise ValueError("SSFP scale exceeds the FP16 range")
        tiny = scales == 0
        if tiny.any():
            # A rounded-zero scale can still encode an exactly representable subnormal group.
            quantum = np.float32(np.finfo(np.float16).smallest_subnormal)
            source = groups[tiny]
            codes = np.clip(np.rint(source / quantum), qmin, qmax)
            if not np.array_equal(codes * quantum, source):
                raise ValueError("SSFP group cannot be represented with a positive FP16 scale")
            scales[tiny] = quantum
        groups /= scales[..., None]
        np.rint(groups, out=groups)
        np.clip(groups, qmin, qmax, out=groups)
        return np.ascontiguousarray(groups.transpose(1, 2, 0), dtype=np.int8), np.ascontiguousarray(scales.T[:, None])
