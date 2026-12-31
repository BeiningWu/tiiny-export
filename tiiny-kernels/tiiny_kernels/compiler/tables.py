"""Deterministic XH2 piecewise-linear tables for fused elementwise expressions."""

import math

from ..xh2.lut import interpolation_table, preset_table


# Eight segments with 32 intervals each, surrounded by one guard interval at either end.
_EXP_CUTS = (-65504, -16, -9, -5, -2, 1, 4, 7, 9, 11.09375, 65504)

TABLE_OPS = frozenset(("sigmoid", "tanh", "gelu", "exp", "silu"))


def table(name: str) -> tuple[bytes, dict]:
    if name == "exp":
        return interpolation_table(_EXP_CUTS, lambda x: math.exp(min(x, math.log(65504))))
    return preset_table(name)
