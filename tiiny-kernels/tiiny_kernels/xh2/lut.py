"""Generate XH2 nonlinear interpolation tables without importing NumPy or the SDK."""

import hashlib
import math
import struct
from collections.abc import Callable
from functools import cache
from itertools import pairwise


TABLE_BYTES = 768
ACTIVATION_PRESETS: tuple[str, ...] = ("silu", "gelu", "sigmoid", "tanh", "relu")
_SILU_CUTS = (
    -20.359375,
    -17.0,
    -4.21484375,
    -0.25830078125,
    -0.0081329345703125,
    -0.0003147125244140625,
    0.00749969482421875,
    0.4765625,
    5.359375,
    133.375,
    65504.0,
)
_GELU_CUTS = (-65504.0, -7.0, -4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0, 7.0, 65504.0)
_SIGMOID_CUTS = (-65504.0, -14.0, -7.0, -4.0, -2.0, 0.0, 2.0, 4.0, 7.0, 14.0, 65504.0)
_GATED_SIGMOID_CUTS = (-20, -10, -6, -4, -2, 0, 2, 4, 6, 10, 20)
_TANH_CUTS = (-65504.0, -8.0, -4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0, 8.0, 65504.0)
_RELU_CUTS = (-65504.0, -16.0, -4.0, -1.0, -0.25, 0.0, 0.25, 1.0, 4.0, 16.0, 65504.0)


def _gelu_tanh(x: float) -> float:
    return 0.5 * x * (1.0 + math.tanh(0.7978845608 * (x + 0.044715 * x**3)))


def _gelu_exact(x: float) -> float:
    return 0.5 * x * (1.0 + math.erf(x / math.sqrt(2.0)))


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(min(-x, 80.0)))


def interpolation_payload(cuts: tuple[float, ...], sample: Callable[[float], float]) -> bytes:
    """Encode eight 32-interval segments, two guard intervals and their FP16 scales."""
    xs = [lo + (hi - lo) * i / 32 for lo, hi in pairwise(cuts[1:-1]) for i in range(32)]
    xs.extend([cuts[-2], cuts[-1], cuts[0]])
    samples = [sample(x) for x in xs]
    counts = (1, *([32] * 8), 1)
    scales = [count / (hi - lo) for count, (lo, hi) in zip(counts, pairwise(cuts), strict=True)]
    return struct.pack("<280e", *samples, *scales, *cuts).ljust(TABLE_BYTES, b"\0")


@cache
def silu_payload() -> bytes:
    """Shared FP16 SiLU table for projections, gated FFNs and expert kernels."""
    return interpolation_payload(_SILU_CUTS, lambda x: x / (1 + math.exp(-x)))


@cache
def gated_sigmoid_payload() -> bytes:
    """Qwen4 GDN and Hyper gates use a narrower range than the generic sigmoid preset."""
    return interpolation_payload(_GATED_SIGMOID_CUTS, _sigmoid)


def table_blob(payload: bytes) -> tuple[bytes, dict]:
    """Wrap one or more consecutive 768-byte tables in a single NPY constant and SDK descriptor."""
    if not payload or len(payload) % TABLE_BYTES:
        raise ValueError("Expected complete XH2 lookup tables")
    header = b"{'descr': '<f2', 'fortran_order': False, 'shape': (%d,), }" % (len(payload) // 2)
    header += b" " * (-(10 + len(header) + 1) % 64) + b"\n"
    blob = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + payload
    key = int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")
    descriptor = dict(hash=key, memspace=200000, name="200000", offset=0, size=len(payload))
    return blob, dict(headers=[descriptor], total_size=len(payload))


def interpolation_table(cuts: tuple[float, ...], sample: Callable[[float], float]) -> tuple[bytes, dict]:
    """Return a single interpolation table and its constant descriptor."""
    return table_blob(interpolation_payload(cuts, sample))


@cache
def _preset_blob(name: str) -> tuple[bytes, int, int]:
    """Cache only immutable NPY bytes and scalar descriptor fields for preset activation LUTs."""
    if name == "silu":
        blob, meta = table_blob(silu_payload())
    elif name in ("gelu", "gelu_tanh"):
        blob, meta = interpolation_table(_GELU_CUTS, _gelu_tanh)
    elif name == "gelu_exact":
        blob, meta = interpolation_table(_GELU_CUTS, _gelu_exact)
    elif name == "sigmoid":
        blob, meta = interpolation_table(_SIGMOID_CUTS, _sigmoid)
    elif name == "tanh":
        blob, meta = interpolation_table(_TANH_CUTS, math.tanh)
    elif name == "relu":
        blob, meta = interpolation_table(_RELU_CUTS, lambda x: max(0.0, x))
    else:
        raise ValueError(f"Unsupported activation preset {name!r}; expected one of {ACTIVATION_PRESETS}")
    header = meta["headers"][0]
    return blob, header["hash"], header["size"]


def preset_table(name: str) -> tuple[bytes, dict]:
    """Return the cached NPY payload and a fresh SDK descriptor dict for a preset activation LUT."""
    blob, key, size = _preset_blob(name)
    descriptor = dict(hash=key, memspace=200000, name="200000", offset=0, size=size)
    return blob, dict(headers=[descriptor], total_size=size)
