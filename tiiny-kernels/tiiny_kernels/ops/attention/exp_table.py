"""Rebuild the XH2 FlashAttention exponential table without NumPy or an SDK snapshot."""

import argparse
import math
import struct
from itertools import pairwise
from pathlib import Path


# XH2 NL uses eight uniform 32-interval segments and one guard interval on each side.
_CUTS = (
    -17.34375,
    -15.71875,
    -10.296875,
    -7.4140625,
    -5.0390625,
    -3.0390625,
    -1.0400390625,
    -0.039794921875,
    -0.008056640625,
    -0.000244140625,
    0.0,
)


def payload() -> bytes:
    """Encode 259 sample slots, 10 scales and 11 cut points as little-endian binary16."""
    samples = [math.exp(lo + (hi - lo) * i / 32) for lo, hi in pairwise(_CUTS[1:-1]) for i in range(32)]
    samples.extend((math.exp(_CUTS[-2]), 1.0, 0.0))
    counts = (1, *([32] * 8), 1)
    scales = [count / (hi - lo) for count, (lo, hi) in zip(counts, pairwise(_CUTS), strict=True)]
    return struct.pack("<280e", *samples, *scales, *_CUTS).ljust(768, b"\0")


def table_bytes() -> bytes:
    # Preserve the NPY 1.0 header and 16-byte alignment for existing content-addressed bundles.
    header = b"{'descr': '<f2', 'fortran_order': True, 'shape': (384,), }"
    header += b" " * (-(10 + len(header) + 1) % 16) + b"\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + payload()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("xb") as stream:
        stream.write(table_bytes())
