"""Per-tile lifetimes for the Q384 attention kernels with specialized head dimensions."""

from __future__ import annotations

from dataclasses import replace
from functools import cache

from ...xh2.resources import SmAllocation, SmLayout, sm_sequence
from .window_plan import mask_scratch, window_scratch


_WORD = 16  # The device's SM instruction addresses are in 16-byte words.
_MATRIX, _SCORE, _EXCHANGE, _SOFTMAX = window_scratch()
_PROBABILITY = replace(_MATRIX, phases=("probability", "pack"))
_PACK = replace(_EXCHANGE, phases=("pack",))
_ZERO_WEIGHT = SmAllocation("ZeroWeight", _EXCHANGE.offset, 16 * _WORD, phases=("zero",))


def _norm_scratch(prefix: str, groups: int, coefficients: int, temporary: int) -> tuple[SmAllocation, ...]:
    """Four parallel heads share cosine/sine rows and each keep their own RMS temporaries."""
    phases = (f"norm_{prefix.lower()}",)
    half = groups * 32 * 32 * 2
    return (
        *sm_sequence(
            0,
            phases,
            *((prefix + suffix, 4 * half) for suffix in ("Lo", "Hi", "LoT", "HiT", "SqLo", "SqHi")),
            (prefix + "InvRms", 4 * groups * 32 * 2),
        ),
        *sm_sequence(
            coefficients * _WORD,
            phases,
            *((prefix + suffix, half) for suffix in ("C_lo", "C_hi", "S_lo", "S_hi")),
        ),
        *sm_sequence(temporary * _WORD, phases, (prefix + "Tmp0", 4 * half), (prefix + "Tmp1", 4 * half)),
    )


@cache
def d64_layout() -> SmLayout:
    """K and Q normalization precede the score transpose. Resident K/V survives all Q windows."""
    return SmLayout(
        (
            *_norm_scratch("K", 8, 0x06100, 0x07400),
            *_norm_scratch("Q", 3, 0x02500, 0x02C00),
            _PROBABILITY,
            _SCORE,
            _PACK,
            _ZERO_WEIGHT,
            SmAllocation("Scratch", _EXCHANGE.offset, 0x2000 * _WORD, phases=("pack_k", "transpose_v")),
            *sm_sequence(_EXCHANGE.offset, ("pv",), ("Scratch128C", 0x1800 * _WORD), ("OTrans", 0x1800 * _WORD)),
            SmAllocation("BroadcastVec", 0x21000 * _WORD, 4 * 96 * _WORD),
            SmAllocation("VPacked", 0x22000 * _WORD, 0x1000 * _WORD),
            SmAllocation("KFp16", 0x24000 * _WORD, 0x2000 * _WORD),
            SmAllocation("KPacked", 0x28000 * _WORD, 0x1000 * _WORD, phases=("pack_k",)),
            SmAllocation("VTrans", 0x28000 * _WORD, 0x4000 * _WORD, phases=("transpose_v",)),
            SmAllocation("StatePing", 0x2C000 * _WORD, 0x0C00 * _WORD),
            SmAllocation("StatePong", 0x2CC00 * _WORD, 0x0C00 * _WORD),
            _SOFTMAX,
            # V is loaded while the K scratch is still live.
            SmAllocation("VFp16", _SOFTMAX.end, 0x2000 * _WORD, phases=("norm_k", "pack_k", "transpose_v")),
            SmAllocation("DeltaO", _SOFTMAX.end, 0x0C00 * _WORD, phases=("pv",)),
            SmAllocation("OResult", 0x32000 * _WORD, 0x1800 * _WORD),
            SmAllocation("QFp16", 0x33800 * _WORD, 0x0C00 * _WORD),
            SmAllocation("QueryBase", 0x34400 * _WORD, 0x0600 * _WORD),
            SmAllocation("MaskRes", 0x34A00 * _WORD, 1024 * 2 // 4),
            *sm_sequence(
                0x35000 * _WORD,
                ("kernel",),
                ("KRawRes0", 0x1000 * _WORD),
                ("KRawRes1", 0x1000 * _WORD),
                ("VStagedRes0", 0x4800 * _WORD),
                ("VStagedRes1", 0x4800 * _WORD),
            ),
        ),
        completed_before=(
            ("zero", "norm_k"),
            ("norm_k", "pack_k"),
            ("pack_k", "transpose_v"),
            ("transpose_v", "norm_q"),
            ("norm_q", "probability"),
            ("probability", "pack"),
            ("pack", "pv"),
        ),
    )


@cache
def d256_layout(scan_capacity: int) -> SmLayout:
    """The paired roles keep separate Q, O and state, sharing one set of K/V buffers."""
    # Large dense buckets scan GM directly. Keep the address marker so their
    # projection units can still be shared with sparse attention at the same stride.
    scan_edges = (("scan_mask", "mask"),) if scan_capacity else ()
    return SmLayout(
        (
            mask_scratch(scan_capacity),
            SmAllocation("Mask", _MATRIX.offset, 1024 * 2 // 4, phases=("mask",)),
            _PROBABILITY,
            _SCORE,
            _PACK,
            _ZERO_WEIGHT,
            *sm_sequence(_MATRIX.offset, ("pv",), ("DeltaO", 0x3000 * _WORD), ("TempD", 0x3000 * _WORD)),
            *sm_sequence(_EXCHANGE.offset, ("stage_k",), ("KStage0", 0x600 * _WORD), ("KStage1", 0x600 * _WORD)),
            # After exchange, the next block may preload bank 0 while PV still reads DeltaO.
            SmAllocation("KPreload", _EXCHANGE.offset, 0x600 * _WORD, phases=("preload",)),
            SmAllocation("BroadcastVec", _EXCHANGE.end, 4 * 96 * _WORD),
            *sm_sequence(
                0x1E200 * _WORD,
                ("kernel",),
                ("StateLeft", 0x1800 * _WORD),
                ("StateRight", 0x1800 * _WORD),
            ),
            *sm_sequence(
                0x21400 * _WORD,
                ("kernel",),
                ("KRaw", 0x4000 * _WORD),
                ("VTrans", 0x4000 * _WORD),
                ("VRaw", 0x4000 * _WORD),
            ),
            _SOFTMAX,
            *sm_sequence(
                _SOFTMAX.end,
                ("kernel",),
                ("OLeft", 0x3000 * _WORD),
                ("ORight", 0x3000 * _WORD),
                ("QLeft", 0x1800 * _WORD),
                ("QRight", 0x1800 * _WORD),
                ("StagedV", 0x4800 * _WORD),
                ("QFp16", 0x3000 * _WORD),
            ),
        ),
        completed_before=(
            *scan_edges,
            ("zero", "stage_k"),
            ("stage_k", "pack"),
            ("mask", "probability"),
            ("probability", "pack"),
            ("pack", "pv"),
            ("pack", "preload"),
        ),
    )


@cache
def cross128_layout() -> SmLayout:
    """K/V staging releases the score and exchange buffers before the first Q window."""
    return SmLayout(
        (
            _PROBABILITY,
            _SCORE,
            _PACK,
            _ZERO_WEIGHT,
            *sm_sequence(
                _MATRIX.offset,
                ("prepare_kv",),
                ("KRaw", 0x2000 * _WORD),
                ("VRaw", 0x2000 * _WORD),
                ("VHeadBuf", 0x1000 * _WORD),
            ),
            SmAllocation("VScratch", _EXCHANGE.offset, 0x1000 * _WORD, phases=("prepare_kv",)),
            *sm_sequence(
                _EXCHANGE.end,
                ("kernel",),
                ("StagedV", 0x4800 * _WORD),
                ("StagedK", 0x3000 * _WORD),
                ("MaskRes", 1024 * 2 // 4),
            ),
            SmAllocation("Max", 0x25A00 * _WORD, 384 * 2),
            SmAllocation("Total", 0x26000 * _WORD, 384 * 2),
            SmAllocation("InvSumLocal", 0x26600 * _WORD, 384 * 2),
            SmAllocation("O", 0x2F000 * _WORD, 0x1800 * _WORD),
            *sm_sequence(
                0x32000 * _WORD,
                ("kernel",),
                ("QFp16", 0x1800 * _WORD),
                ("QHmfp8", 0x0C00 * _WORD),
            ),
        ),
        completed_before=(("zero", "prepare_kv"), ("prepare_kv", "probability"), ("probability", "pack")),
    )
