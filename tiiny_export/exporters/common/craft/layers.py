"""Layer construction policies shared by Craft exporters."""

from __future__ import annotations

from typing import Literal

from tiiny_craft import nn


def vision_linear(
    in_features: int,
    out_features: int,
    *,
    bias: bool,
    bits: Literal[4, 5, 6, 7, 8] | None,
) -> nn.Linear:
    """Use SSFP only for vision projections with both widths aligned to 64.

    These encoders keep floating weights for unaligned outputs even when
    Craft can pad the output channels offline.
    """
    if bits is None or in_features % 64 or out_features % 64:
        return nn.Linear(in_features, out_features, bias=bias, precision=None)
    return nn.Linear(in_features, out_features, bias=bias, bits=bits)
