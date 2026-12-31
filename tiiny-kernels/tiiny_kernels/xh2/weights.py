"""Versioned XH2 weight layouts and packing entry points for SSFP projections."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from ..spec import Port
from ..weights import SSFP, WeightSpec
from .linear import (
    CORES,
    FIELD_DMA_LIMIT,
    MACRO_FIELDS,
    MACROS,
    TILES_PER_CORE,
    field_bytes,
    weight_segments,
)
from .stream_gemm import BLOCK_COLUMNS, STEP_DEPTH


if TYPE_CHECKING:
    import numpy as np


_EXPERT_SHAPES = {"gate": (256, 512, 2048), "up": (256, 512, 2048), "down": (256, 2048, 512)}
_EXPERT_ROLES = frozenset(_EXPERT_SHAPES)
_SHARED_SHAPES = {f"shared_{role}": shape[1:] for role, shape in _EXPERT_SHAPES.items()}
_TILE_WIDTH_ALIGN = TILES_PER_CORE * 32  # 128 channels per tile-major scale row.


def _pad_tile_width(width: int) -> int:
    return (width + _TILE_WIDTH_ALIGN - 1) // _TILE_WIDTH_ALIGN * _TILE_WIDTH_ALIGN


def _check_tile_planes(count: int, width: int, depth: int) -> int:
    """Validate tile-major [E,N,K] / [N,K] tables and return padded N."""
    if depth % 64:
        raise ValueError("XH2 tile-major depth must be a multiple of 64")
    if width % 64:
        raise ValueError("XH2 tile-major output width must be a multiple of 64")
    padded = _pad_tile_width(width)
    # Keep each tile's exponent plane 64-byte aligned and all segment offsets 256-byte aligned.
    if (count * (padded // _TILE_WIDTH_ALIGN) * (depth // 64)) % 2:
        raise ValueError("XH2 weight table must contain an even number of tile scale records")
    return padded


def _check_projection(depth: int, columns: int) -> None:
    """Validate one core's packed records. The selected kernel checks row transfers and SM."""
    if not STEP_DEPTH < depth <= 8192 or depth % STEP_DEPTH not in (0, 256):
        raise ValueError("Unsupported XH2 projection depth per core")
    if columns % BLOCK_COLUMNS:
        raise ValueError("XH2 projection width per core must be a multiple of 256")
    if field_bytes(depth, columns) > FIELD_DMA_LIMIT:
        raise ValueError("XH2 projection exceeds the field DMA limit")


@dataclass(frozen=True)
class WeightLayout:
    """Single projection. Logical axes are [N,K] or [E,N,K], before device sharding."""

    role: str
    logical_shape: tuple[int, ...]
    wb_order: bool = field(default=False, kw_only=True)
    quant: SSFP | None = field(default=None, kw_only=True)
    weight_spec: WeightSpec = field(init=False, repr=False)

    def __post_init__(self) -> None:
        shape = tuple(self.logical_shape)
        if not isinstance(self.role, str) or any(type(d) is not int or d <= 0 for d in shape):
            raise ValueError("Expected a projection role and positive integer weight dimensions")
        if type(self.wb_order) is not bool or (self.wb_order and self.role != "down"):
            raise ValueError("WB order is only available for the routed Down projection")
        if self.quant is not None and not isinstance(self.quant, SSFP):
            raise TypeError("Expected an SSFP quantization specification")
        if self.role in ("linear", "linear_padded", "linear_k_sharded"):
            if len(shape) != 2:
                raise ValueError("Expected a linear weight [N,K]")
            width, depth = shape
            if self.role == "linear_k_sharded":
                if depth % CORES:
                    raise ValueError("K-sharded linear input width must be divisible by core count")
                _check_projection(depth // CORES, width)
            else:
                if self.role == "linear_padded":
                    if width % (CORES * BLOCK_COLUMNS) != BLOCK_COLUMNS:
                        raise ValueError("Padded linear output width must be an odd multiple of 256")
                    width += BLOCK_COLUMNS
                if width % CORES:
                    raise ValueError("Linear output width must be divisible by core count")
                _check_projection(depth, width // CORES)
            kind, bits = "linear", 8
        elif self.role == "linear_w4":
            if len(shape) != 2:
                raise ValueError("Expected a W4 linear weight [N,K]")
            width, depth = shape
            _check_tile_planes(1, width, depth)
            kind, bits = "linear", 4
        elif self.role in _EXPERT_ROLES:
            if len(shape) != 3:
                raise ValueError("Expected an expert weight [E,N,K]")
            experts, width, depth = shape
            _check_tile_planes(experts, width, depth)
            if self.wb_order and (width, depth) != (2048, 512):
                raise ValueError("WB order is only available for the (2048, 512) routed Down projection")
            kind, bits = "experts", 4
        elif self.role in _SHARED_SHAPES:
            if shape != _SHARED_SHAPES[self.role]:
                raise ValueError("Expected a matching shared expert projection")
            kind, bits = "linear", 8
        else:
            raise ValueError(f"Unsupported XH2 weight role {self.role!r}")
        quant = self.quant or SSFP(bits)
        if self.role in _SHARED_SHAPES:
            if quant.bits not in (4, 8):
                raise ValueError(f"Unsupported SSFP{quant.bits} for XH2 {self.role}, expected SSFP4 or SSFP8")
        elif self.role in _EXPERT_ROLES or self.role == "linear_w4":
            if not 4 <= quant.bits <= 8:
                raise ValueError(f"Unsupported SSFP{quant.bits} for XH2 {self.role}, expected SSFP4 through SSFP8")
        elif quant.bits != bits:
            raise ValueError(f"Unsupported SSFP{quant.bits} for XH2 {self.role}, expected SSFP{bits}")
        spec = WeightSpec(kind, shape, quant)
        object.__setattr__(self, "quant", quant)
        object.__setattr__(self, "logical_shape", shape)
        object.__setattr__(self, "weight_spec", spec)

    @classmethod
    def from_spec(cls, spec: WeightSpec, *, role: str = "linear", wb_order: bool = False) -> WeightLayout:
        """Select an existing XH2 layout only when it preserves the requested quantization."""
        if not isinstance(spec, WeightSpec):
            raise TypeError("Expected a WeightSpec")
        layout = cls(role, spec.shape, wb_order=wb_order, quant=spec.quant)
        if layout.weight_spec != spec:
            raise ValueError(f"Weight specification does not match XH2 role {role!r}")
        return layout

    @classmethod
    def linear(cls, in_features: int, out_features: int) -> WeightLayout:
        """W8 bias-free Linear, split evenly over the global output channels."""
        return cls("linear", (out_features, in_features))

    @classmethod
    def linear_padded(cls, in_features: int, out_features: int) -> WeightLayout:
        """W8 bias-free Linear with an odd number of 256-col blocks, right-padded by one zero block on Core 1."""
        return cls("linear_padded", (out_features, in_features))

    @classmethod
    def linear_k_sharded(cls, in_features: int, out_features: int) -> WeightLayout:
        """W8 bias-free Linear, split evenly over the global input channels."""
        return cls("linear_k_sharded", (out_features, in_features))

    @classmethod
    def linear_w4(cls, in_features: int, out_features: int, *, quant: SSFP = SSFP(4)) -> WeightLayout:
        """W4-W8 bias-free Linear in tile-major order, padded to a multiple of 128 output channels."""
        if not isinstance(quant, SSFP):
            raise TypeError("Expected an SSFP quantization specification for tile-major weights")
        return cls("linear_w4", (out_features, in_features), quant=quant)

    @classmethod
    def expert(
        cls,
        role: str,
        shape: tuple[int, int, int] | None = None,
        *,
        wb_order: bool = False,
        quant: SSFP = SSFP(4),
    ) -> WeightLayout:
        """W4 or W8 table indexed by expert ID. WB order requires Down (2048, 512)."""
        if not isinstance(role, str) or role not in _EXPERT_ROLES:
            raise ValueError("Expected expert role gate, up or down")
        target_shape = _EXPERT_SHAPES[role] if shape is None else shape
        if not isinstance(quant, SSFP):
            raise TypeError("Expected an SSFP quantization specification for routed weights")
        return cls(role, target_shape, wb_order=wb_order, quant=quant)

    @classmethod
    def shared(cls, role: str, *, quant: SSFP = SSFP(8)) -> WeightLayout:
        """Shared W4 or W8 projection with prearranged WB records."""
        if not isinstance(role, str) or role not in _EXPERT_SHAPES:
            raise ValueError("Expected shared expert role gate, up or down")
        if not isinstance(quant, SSFP):
            raise TypeError("Expected an SSFP quantization specification for shared weights")
        return cls(f"shared_{role}", _EXPERT_SHAPES[role][1:], quant=quant)

    @property
    def bits(self) -> int:
        return self.weight_spec.quant.bits

    @property
    def mantissa_shape(self) -> tuple[int, ...]:
        return self.weight_spec.mantissa_shape

    @property
    def scale_shape(self) -> tuple[int, ...]:
        return self.weight_spec.scale_shape

    @property
    def padded_width(self) -> int:
        width = self.logical_shape[-2]
        if self.role == "linear_padded":
            return width + BLOCK_COLUMNS
        if self.role == "linear_w4" or self.role in _EXPERT_ROLES:
            return _pad_tile_width(width)
        return width

    @property
    def segments(self) -> tuple[tuple[str, int, int], ...]:
        """Ordered (name, byte offset, byte count) ranges within one read-only port."""
        width, depth = self.logical_shape[-2:]
        if self.role == "linear":
            return weight_segments(depth, width // CORES)
        if self.role == "linear_padded":
            return weight_segments(depth, self.padded_width // CORES)
        if self.role == "linear_k_sharded":
            return weight_segments(depth // CORES, width)
        if self.role in _SHARED_SHAPES:
            # Two cores x two K steps for Gate/Up, or one core x four output blocks for Down.
            fields = 4 * TILES_PER_CORE * MACROS * MACRO_FIELDS
            m = width * depth * self.bits // 8
            return (("mantissa", 0, m), ("macro_fields", m, fields))
        count = self.logical_shape[0] if len(self.logical_shape) == 3 else 1
        elements = count * self.padded_width * depth
        m, e = elements * self.bits // 8, elements // 64
        return (("mantissa", 0, m), ("exponent", m, e), ("significand", m + e, e * 2))

    @property
    def nbytes(self) -> int:
        _, start, size = self.segments[-1]
        return start + size

    @property
    def port(self) -> Port:
        return Port((1, 1, self.nbytes), "256C", (1, 1, 256), "int8")

    def to_dict(self) -> dict:
        """JSON-compatible layout ABI. Increment version when the physical mapping changes."""
        if self.role == "linear":
            name, sharding = "ssfp8_linear", "output"
        elif self.role == "linear_padded":
            name, sharding = "ssfp8_linear_padded", "output"
        elif self.role == "linear_k_sharded":
            name, sharding = "ssfp8_linear_k_sharded", "input"
        elif self.role == "linear_w4":
            padded = self.padded_width > self.logical_shape[-2]
            name, sharding = (f"ssfp{self.bits}_linear_padded" if padded else f"ssfp{self.bits}_linear"), "tile_major"
        elif self.role in _SHARED_SHAPES:
            name = f"ssfp{self.bits}_shared_expert"
            sharding = "single_core" if self.role == "shared_down" else "dual_core_output"
        elif self.wb_order:
            name, sharding = f"ssfp{self.bits}_expert_wb_down", "wb_tile"
        elif self.padded_width > self.logical_shape[-2]:
            name, sharding = f"ssfp{self.bits}_expert_padded", "expert"
        else:
            name, sharding = f"ssfp{self.bits}_expert", "expert"
        return dict(
            target="xh2",
            name=name,
            version=1,
            bits=self.bits,
            role=self.role,
            logical_shape=list(self.logical_shape),
            group_axis=self.weight_spec.quant.group_axis,
            group_size=self.weight_spec.quant.group_size,
            sharding=sharding,
            segments=[dict(name=name, offset=offset, size=size) for name, offset, size in self.segments],
            alignment=256,
            nbytes=self.nbytes,
            port=dict(shape=list(self.port.shape), layout=self.port.layout, block=list(self.port.block), dtype="int8"),
        )

    @classmethod
    def from_dict(cls, value: dict) -> WeightLayout:
        """Reject unknown layout versions and inconsistent derived fields."""
        if not isinstance(value, dict) or not isinstance(value.get("logical_shape"), list):
            raise ValueError("Expected an XH2 weight layout")
        layout = cls(
            value.get("role"),
            tuple(value["logical_shape"]),
            wb_order=value.get("sharding") == "wb_tile",
            quant=SSFP(value.get("bits")),
        )
        if json.dumps(value, sort_keys=True) != json.dumps(layout.to_dict(), sort_keys=True):
            raise ValueError("Unexpected XH2 weight layout or version")
        return layout

    @property
    def fingerprint(self) -> str:
        """Content-independent identity for compiler and packing caches."""
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def pack_logical_weight(layout: WeightLayout, value: np.ndarray) -> np.ndarray:
    """Quantize one FP16/FP32 [N,K] projection and pack its read-only XH2 port."""
    if not isinstance(layout, WeightLayout):
        raise TypeError("Expected a WeightLayout")
    return pack_weights(layout, *layout.weight_spec.quantize_linear(value))


def pack_weights(
    layout: WeightLayout, mantissa: np.ndarray, scale: np.ndarray, *, out: np.ndarray | None = None
) -> np.ndarray:
    """Pack existing logical INT8 mantissas and FP16 scales without requantizing."""
    from .packing import ssfp

    if not isinstance(layout, WeightLayout):
        raise TypeError("Expected a WeightLayout")
    return ssfp.pack_weights(layout, mantissa, scale, out=out)


def unpack_weights(
    layout: WeightLayout, packed: np.ndarray, *, expert_id: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Decode one projection or one expert into logical mantissas and scales."""
    from .packing import ssfp

    if not isinstance(layout, WeightLayout):
        raise TypeError("Expected a WeightLayout")
    return ssfp.unpack_weights(layout, packed, expert_id=expert_id)


@lru_cache(maxsize=1)
def packer_version() -> str:
    """Identify the XH2 packing implementation separately from the stable layout ABI."""
    from .packing import linear_weights, ssfp

    digest = hashlib.sha256()
    for module in (ssfp, linear_weights):
        digest.update(Path(module.__file__).read_bytes())
    return digest.hexdigest()
