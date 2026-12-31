"""Shared GDR data ports, device sources and recurrent lookup table."""

import math
from functools import cache
from pathlib import Path

from ...spec import Port
from ...xh2.lut import interpolation_payload
from .layout import HEADS, HISTORY_ROWS, QKV_WIDTH, WIDTH


CSRC = Path(__file__).with_name("csrc")
CONV_HISTORY = Port((HISTORY_ROWS, QKV_WIDTH), "128C", (1, 128))
STATE = Port((1, HEADS, WIDTH, WIDTH), "128C", (1, 1, 1, 128))
STEP_NAMES = ("Query", "Key", "Value", "Gate", "Beta", "State")


def step_ports(rows: int, *, paired: bool) -> tuple[Port, Port, Port]:
    """Return the Q/K, value and gate/beta ports for a recurrent update."""
    heads = HEADS // 2 if paired else HEADS
    if rows == 1:
        # In the padded 4C32W gate and beta ports only the first 64-byte row holds data.
        qk = Port((1, heads, 1, WIDTH), "128C", (1, 1, 1, 128))
        value = Port((1, HEADS, 1, WIDTH), "128C", (1, 1, 1, 128))
        scalar = Port((1, HEADS, 1), "4C32W", (1, 32, 4), strides=(0, 2, 64))
    else:
        qk = Port((rows, heads, WIDTH), "128C", (1, 1, 128))
        value = Port((rows, HEADS, WIDTH), "128C", (1, 1, 128))
        scalar = Port((rows * HEADS,), "128C", (128,))
    return qk, value, scalar


# Match Craft's GDRRecurrentScan exp table. The elementwise DSL and softmax use different knots.
_EXP_CUTS = (
    -17.609375,
    -15.1484375,
    -7.984375,
    -4.640625,
    -2.265625,
    -0.265625,
    1.7333984375,
    3.708984375,
    7.10546875,
    10.9296875,
    11.0859375,
)


@cache
def exp_payload() -> bytes:
    """The recurrent scan's exponential interpolation table."""
    return interpolation_payload(_EXP_CUTS, math.exp)
