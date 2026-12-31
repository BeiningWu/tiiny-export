"""Map logical SSFP planes to XH2 weight records and back."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..linear import MACRO_FIELDS
from .linear_weights import macro_map, pack_macros
from .linear_weights import pack_weights as linear_pack


if TYPE_CHECKING:
    import numpy as np

    from ..weights import WeightLayout


def _scale_fields(scale: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    import numpy as np

    raw = scale.view(np.uint16)
    exponent = raw >> 10
    biased = (np.maximum(exponent, 1) + 102).astype(np.uint8)
    significand = ((raw & 1023) | ((exponent != 0).astype(np.uint16) << 10)).astype("<u2", copy=False)
    return biased, significand


def _pad_tile_planes(mantissa: np.ndarray, scale: np.ndarray, padded_width: int) -> tuple[np.ndarray, np.ndarray]:
    """Right-pad a single (groups, 64/1, width) plane pair to a multiple of 128 channels."""
    import numpy as np

    groups, _, width = mantissa.shape
    if padded_width == width:
        return mantissa, scale
    pad = padded_width - width
    pad_m = np.zeros((groups, 64, pad), dtype=np.int8)
    pad_s = np.ones((groups, 1, pad), dtype=np.float16)
    return np.concatenate((mantissa, pad_m), axis=-1), np.concatenate((scale, pad_s), axis=-1)


def _check_and_trim_tile_pad(mantissa: np.ndarray, scale: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray]:
    import numpy as np

    if mantissa.shape[-1] == width:
        return mantissa, scale
    if np.any(mantissa[..., width:] != 0) or np.any(scale[..., width:] != 1):
        raise ValueError("Invalid trailing padding in padded tile-major weight")
    return mantissa[..., :width], scale[..., :width]


def _encode_mantissa(codes: np.ndarray, bits: int) -> np.ndarray:
    """Encode adjacent output channels LSB-first for expanding GM loads (W4-W7) or raw W8."""
    import numpy as np

    raw = codes.view(np.uint8)
    if bits == 8:
        return raw
    if bits == 4:
        return (raw[..., ::2] & 15) | (raw[..., 1::2] << 4)
    if raw.shape[-1] % 8 != 0:
        raise ValueError(f"SSFP{bits} packing requires innermost extent divisible by 8, got {raw.shape[-1]}")
    v = raw.reshape(*raw.shape[:-1], raw.shape[-1] // 8, 8).astype(np.uint64)
    mask = np.uint64((1 << bits) - 1)
    acc = np.zeros(v.shape[:-1], dtype=np.uint64)
    for k in range(8):
        acc |= (v[..., k] & mask) << np.uint64(k * bits)
    out = np.empty((*v.shape[:-1], bits), dtype=np.uint8)
    for b in range(bits):
        out[..., b] = (acc >> np.uint64(8 * b)) & np.uint64(0xFF)
    return out.reshape(*raw.shape[:-1], raw.shape[-1] * bits // 8)


def _decode_mantissa(data: np.ndarray, bits: int) -> np.ndarray:
    """Decode one contiguous int8 stream, including sign extension on W4-W7."""
    import numpy as np

    if bits == 8:
        return data
    if bits == 4:
        signed = np.empty(data.size * 2, dtype=np.int8)
        signed[::2] = (data << 4) >> 4
        signed[1::2] = data >> 4
        return signed
    raw = data.view(np.uint8).ravel()
    if raw.size % bits != 0:
        raise ValueError(f"SSFP{bits} stream byte length {raw.size} must be divisible by {bits}")
    raw = raw.reshape(-1, bits)
    acc = np.zeros(raw.shape[0], dtype=np.uint64)
    for b in range(bits):
        acc |= raw[:, b].astype(np.uint64) << np.uint64(8 * b)
    mask = np.uint64((1 << bits) - 1)
    lanes = np.empty((raw.shape[0], 8), dtype=np.uint8)
    for k in range(8):
        lanes[:, k] = (acc >> np.uint64(k * bits)) & mask
    shift = 8 - bits
    signed = ((lanes << shift).view(np.int8)) >> shift
    return np.ascontiguousarray(signed.ravel())


def _planes(mantissa: np.ndarray, scale: np.ndarray, bits: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack one expert or one output shard into the tile-addressable TE planes."""
    import numpy as np

    groups, _, width = mantissa.shape
    m = _encode_mantissa(mantissa.reshape(groups, 64, width // 32, 32).transpose(2, 0, 1, 3), bits)
    biased, significand = _scale_fields(scale)

    def tile_major(x):
        fields = x.reshape(groups, width // 128, 4, 32).transpose(2, 1, 0, 3)
        return np.ascontiguousarray(fields).view(np.uint8)

    return np.ascontiguousarray(m), tile_major(biased), tile_major(significand)


# Down has four projection blocks, four WB macros and eight K groups.
# Physical WB groups 0..4 and 6..8 are live. The device leaves group 5 zero.
_DOWN_GROUP_ORDER = (0, 1, 2, 6, 7, 3, 4, 5)


def _pack_down_fields(exponents: np.ndarray, significands: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Assign each block's four records to their consuming tile before DMA."""
    import numpy as np

    def records(fields):
        # Source tile becomes the WB macro. The original output group selects the destination tile.
        source = fields.reshape(4, 4, 4, 8, -1)
        return np.take(source.transpose(2, 1, 0, 3, 4), _DOWN_GROUP_ORDER, axis=3)

    exp = records(exponents)
    sig = records(significands)
    # Each significand group is a full GM line. Two strided loads can skip
    # the unused WB slot directly. Exponents are 32 B each and split in SM.
    left = sig[..., :5, :].reshape(4, -1)
    right = sig[..., 5:, :].reshape(4, -1)
    return exp, np.concatenate((left, right), axis=1)


def _unpack_down_fields(exponents: np.ndarray, significands: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Restore the tile-major [4, 16, 8, 32] logical scale fields of one expert."""
    import numpy as np

    def restore(records):
        fields = np.take(records.reshape(4, 4, 4, 8, 32), np.argsort(_DOWN_GROUP_ORDER), axis=3)
        return fields.transpose(2, 1, 0, 3, 4).reshape(4, 16, 8, 32)

    sig = significands.reshape(4, -1)
    split = 16 * 5 * 32
    left = sig[:, :split].reshape(4, 16, 5, 32)
    right = sig[:, split:].reshape(4, 16, 3, 32)
    return restore(exponents), restore(np.concatenate((left, right), axis=2))


def _pack_shared(layout: WeightLayout, mantissa: np.ndarray, scale: np.ndarray, out: np.ndarray) -> None:
    """Each 32/64 KiB mantissa load fills four WB macros in SM. Both formats use identical scale records."""
    import numpy as np

    offset = layout.segments[1][1]
    data = out.ravel()
    fields = data[offset:].view(np.uint8)
    if layout.role == "shared_down":
        # Down owns [tile, output block, macro]. Each macro has eight K groups and one inactive slot.
        codes = mantissa.reshape(8, 64, 4, 4, 4, 32).transpose(3, 2, 4, 0, 1, 5)
        data[:offset] = _encode_mantissa(codes, layout.bits).view(np.int8).ravel()
        records = fields.reshape(4, 4, 4, MACRO_FIELDS)
        records.fill(0)
        _, live, groups = macro_map(0, 0, 0, groups=8)
        exponent, significand = _scale_fields(scale)
        for src, dst in ((exponent, records[..., 256:544]), (significand, records[..., 576:].view("<u2"))):
            values = src.reshape(8, 4, 4, 4, 32).transpose(2, 1, 3, 0, 4)
            dst.reshape(4, 4, 4, 9, 32)[..., live, :] = values[..., groups, :]
        return

    # Gate/Up use Linear's WB records but store the upper 1024 K channels first on each tile.
    cores = [_planes(mantissa[..., i : i + 256], scale[..., i : i + 256], 8) for i in (0, 256)]
    codes = np.stack([m for m, _, _ in cores]).reshape(2, 4, 2, 2, 16, 64, 32)
    ordered = codes.transpose(0, 1, 3, 2, 4, 5, 6)[:, :, ::-1]
    data[:offset] = _encode_mantissa(ordered, layout.bits).view(np.int8).ravel()
    fields[:] = pack_macros(cores, 2048, 256, metadata_only=True).view(np.uint8).ravel()


def pack_weights(
    layout: WeightLayout, mantissa: np.ndarray, scale: np.ndarray, *, out: np.ndarray | None = None
) -> np.ndarray:
    """Convert logical signed INT8 mantissas and positive FP16 scales into one dense V2 INT8 weight."""
    import numpy as np

    if not isinstance(mantissa, np.ndarray) or mantissa.dtype != np.int8 or mantissa.shape != layout.mantissa_shape:
        raise ValueError(f"Expected int8 mantissa {layout.mantissa_shape}")
    if not isinstance(scale, np.ndarray) or scale.dtype != np.float16 or scale.shape != layout.scale_shape:
        raise ValueError(f"Expected float16 scale {layout.scale_shape}")
    if layout.bits < 8:
        qmin = -(1 << (layout.bits - 1))
        qmax = -qmin - 1
        if mantissa.min() < qmin or mantissa.max() > qmax:
            raise ValueError(f"SSFP{layout.bits} mantissas must be in [{qmin}, {qmax}]")
    if not np.isfinite(scale).all() or scale.min() <= 0:
        raise ValueError("Expected positive finite SSFP scales")
    if out is not None and (
        not isinstance(out, np.ndarray)
        or out.shape != layout.port.shape
        or out.dtype != np.int8
        or not out.flags.c_contiguous
        or not out.flags.writeable
        or np.may_share_memory(out, mantissa)
        or np.may_share_memory(out, scale)
    ):
        raise ValueError("Expected a separate writable contiguous INT8 output matching the weight port")
    if layout.role in ("linear", "linear_padded", "linear_k_sharded"):
        width, depth = layout.logical_shape
        if layout.role == "linear":
            half = width // 2
            cores = [
                _planes(mantissa[..., start : start + half], scale[..., start : start + half], 8) for start in (0, half)
            ]
            result = linear_pack(cores, depth, half)
        elif layout.role == "linear_padded":
            groups = depth // 64
            half = (width + 256) // 2
            pad_m = np.zeros((groups, 64, 256), dtype=np.int8)
            pad_s = np.ones((groups, 1, 256), dtype=np.float16)
            m1 = np.concatenate((mantissa[..., half:], pad_m), axis=-1)
            s1 = np.concatenate((scale[..., half:], pad_s), axis=-1)
            cores = [
                _planes(mantissa[..., :half], scale[..., :half], 8),
                _planes(m1, s1, 8),
            ]
            result = linear_pack(cores, depth, half)
        else:
            half_depth = depth // 2
            half_groups = half_depth // 64
            cores = [
                _planes(mantissa[start : start + half_groups], scale[start : start + half_groups], 8)
                for start in (0, half_groups)
            ]
            result = linear_pack(cores, half_depth, width)
        if out is None:
            return result
        out[:] = result
        return out

    if out is None:
        out = np.empty(layout.port.shape, dtype=np.int8)
    if layout.role.startswith("shared_"):
        _pack_shared(layout, mantissa, scale, out)
        return out
    data = out.view(np.uint8).ravel()
    _, (_, exp_offset, _), (_, sig_offset, _) = layout.segments
    padded = layout.padded_width
    if layout.role == "linear_w4":
        m_pad, s_pad = _pad_tile_planes(mantissa, scale, padded)
        codes, exp, payload = _planes(m_pad, s_pad, layout.bits)
        data[:exp_offset] = codes.ravel()
        data[exp_offset:sig_offset] = exp.ravel()
        data[sig_offset:] = payload.ravel()
        return out
    experts = layout.logical_shape[0]
    weights = data[:exp_offset].reshape(experts, -1)
    exponents = data[exp_offset:sig_offset].reshape(4, experts, -1)
    significands = data[sig_offset:].reshape(4, experts, -1)
    # Keep temporary memory bounded to one expert. The field planes are tile-major across the whole table.
    for i in range(experts):
        m_pad, s_pad = _pad_tile_planes(mantissa[i], scale[i], padded)
        codes, exp, payload = _planes(m_pad, s_pad, layout.bits)
        if layout.wb_order:
            exp, payload = _pack_down_fields(exp, payload)
        weights[i] = codes.ravel()
        exponents[:, i] = exp.reshape(4, -1)
        significands[:, i] = payload.reshape(4, -1)
    return out


def _scales(exponents: np.ndarray, significands: np.ndarray) -> np.ndarray:
    """Reconstruct the FP16 bits. Exponent 103 represents subnormals and the first normal bin."""
    import numpy as np

    subnormal = significands < 1024
    if (
        exponents.min() < 103
        or exponents.max() > 132
        or significands.min() < 1
        or significands.max() > 2047
        or np.any(subnormal & (exponents != 103))
    ):
        raise ValueError("Invalid SSFP scale fields")
    exponent = np.where(subnormal, 0, exponents - 102).astype(np.uint16)
    bits = (exponent << 10) | (significands & 1023)
    return bits.view(np.float16)


def _linear_scales(records: np.ndarray, width: int, groups: int, *, k_sharded: bool = False) -> np.ndarray:
    """Locate each logical K group directly in a WB record, independently of the forward macro map."""
    import numpy as np

    blocks = width // 256 if k_sharded else width // 512
    core_groups = groups // 2 if k_sharded else groups
    records = records.reshape(2, 4, blocks, (core_groups + 15) // 16, 4, MACRO_FIELDS)
    shape = (*records.shape[:-1], 9, 32)
    exponents = records[..., 256:544].reshape(shape)
    significands = records[..., 576:].view("<u2").reshape(shape)
    channel = np.arange(width // 32)[:, None]
    group = np.arange(core_groups)[None, :]
    step = (core_groups - 1) // 16 - group // 16
    local = group % 16
    tail = (step == 0) & (core_groups % 16 != 0)
    # Full steps visit WB rows high, low, middle and pair two macros per channel group.
    # A four-group first step instead broadcasts one macro to each of two tiles.
    tile = np.where(tail, channel % 8 // 4, channel % 8 // 2)
    macro = np.where(tail, channel % 4, channel % 2 * 2 + local // 3 % 2)
    row = np.where(tail, local // 3 * 2, np.array([0, 2, 1])[local // 6])
    core = slice(None) if k_sharded else channel // (blocks * 8)
    index = (core, tile, channel // 8 % blocks, step, macro, row * 3 + local % 3)
    # For K sharding the leading core dimension belongs to the K groups.
    return _scales(exponents[index], significands[index]).swapaxes(-3, -2).reshape(groups, 1, width)


def unpack_weights(
    layout: WeightLayout, packed: np.ndarray, *, expert_id: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Decode one projection or one expert into logical INT8 mantissas and FP16 scales for verification."""
    import numpy as np

    if (
        not isinstance(packed, np.ndarray)
        or packed.dtype != np.int8
        or packed.shape != layout.port.shape
        or not packed.flags.c_contiguous
    ):
        raise ValueError("Expected a contiguous INT8 table matching the weight port")
    width, depth = layout.logical_shape[-2:]
    groups = depth // 64
    _, second, size = layout.segments[1]
    third = second + size
    data = packed.ravel()
    if layout.segments[1][0] == "macro_fields":
        if expert_id is not None:
            raise ValueError("A dense projection has no expert axis")
        records = data[second:third].view(np.uint8)
        if layout.role == "linear_k_sharded":
            codes = data[:second].reshape(2, width // 32, groups // 2, 64, 32)
            mantissa = codes.transpose(0, 2, 3, 1, 4).reshape(groups, 64, width)
            scale = _linear_scales(records, width, groups, k_sharded=True)
        else:
            codes = _decode_mantissa(data[:second], layout.bits)
            padded = width + 256 if layout.role == "linear_padded" else width
            if layout.role == "shared_down":
                codes = codes.reshape(4, 4, 4, 8, 64, 32).swapaxes(0, 1)
                # Undo WB high/low/middle traversal and restore output-block order.
                fields = records.reshape(4, 4, 4, MACRO_FIELDS).swapaxes(0, 1)
                index = [0, 1, 2, 6, 7, 8, 3, 4]
                exp = fields[..., 256:544].reshape(-1, 9, 32)[:, index]
                sig = fields[..., 576:].view("<u2").reshape(-1, 9, 32)[:, index]
                scale = _scales(exp, sig).transpose(1, 0, 2).reshape(groups, 1, width)
            else:
                if layout.role in ("shared_gate", "shared_up"):
                    codes = codes.reshape(2, 4, 2, 2, 16, 64, 32)[:, :, ::-1].swapaxes(2, 3)
                scale = _linear_scales(records, padded, groups)
            codes = codes.reshape(padded // 32, groups, 64, 32)
            mantissa = codes.transpose(1, 2, 0, 3).reshape(groups, 64, padded)
            if padded != width:
                if np.any(mantissa[..., width:] != 0) or np.any(scale[..., width:] != 1):
                    raise ValueError("Invalid trailing padding in linear_padded weight")
                mantissa = mantissa[..., :width]
                scale = scale[..., :width]
        # Also verify the replicated tail, inactive macro fields and SM zero page.
        if not np.array_equal(pack_weights(layout, mantissa, scale), packed):
            raise ValueError("Inconsistent macro fields or zero page")
        return mantissa, scale

    padded = layout.padded_width
    experts = layout.weight_spec.experts
    if experts is None:
        if expert_id is not None:
            raise ValueError("A linear projection has no expert axis")
        experts, expert_id = 1, 0
    elif type(expert_id) is not int or not 0 <= expert_id < experts:
        raise ValueError(f"Expected an expert ID in [0, {experts})")
    # Select the expert before expanding W4 so workspace stays bounded to one projection.
    payload = data[:second].reshape(experts, -1)[expert_id]
    codes = _decode_mantissa(payload, layout.bits).reshape(padded // 32, groups, 64, 32)
    mantissa = codes.transpose(1, 2, 0, 3).reshape(groups, 64, padded)
    shape = (4, experts, padded // 128, groups, 32)
    exponents = data[second:third].view(np.uint8).reshape(shape)[:, expert_id]
    significands = data[third:].view("<u2").reshape(shape)[:, expert_id]
    if layout.wb_order:
        exponents, significands = _unpack_down_fields(exponents, significands)
    scale = _scales(exponents, significands).transpose(2, 1, 0, 3).reshape(groups, 1, padded)
    return _check_and_trim_tile_pad(mantissa, scale, width)
