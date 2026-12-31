"""Configurable XH2 nonlinear interpolation tables for gated FFN activations."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise

from ...xh2.lut import interpolation_table, preset_table


@dataclass(frozen=True)
class ActivationTable:
    """Piecewise-linear XH2 NL lookup table specification (8x32 intervals + 2 guard intervals)."""

    name: str
    cuts: tuple[float, ...]
    sample: Callable[[float], float]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("activation name must be a nonempty string")
        cuts = tuple(self.cuts)
        if (
            len(cuts) != 11
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in cuts)
            or any(a >= b for a, b in pairwise(cuts))
        ):
            raise ValueError("activation cuts must be 11 strictly increasing finite numbers")
        if not callable(self.sample):
            raise TypeError("activation sample must be callable")
        object.__setattr__(self, "cuts", cuts)

    def build(self) -> tuple[bytes, dict]:
        """Generate the NPY payload and SDK constant descriptor."""
        return interpolation_table(self.cuts, self.sample)


ACTIVATIONS: tuple[str, ...] = ("silu", "gelu", "gelu_tanh", "gelu_exact", "sigmoid", "tanh", "relu")


def resolve_activation(activation: str | ActivationTable = "silu") -> tuple[str, bytes, dict]:
    """Return ``(canonical_name, lut_bytes, lut_header)`` for a gated FFN activation."""
    if isinstance(activation, ActivationTable):
        return activation.name, *activation.build()
    if not isinstance(activation, str):
        raise TypeError("activation must be a preset name or an ActivationTable")
    if activation not in ACTIVATIONS:
        raise ValueError(f"Unsupported FFN activation {activation!r}; expected one of {ACTIVATIONS} or ActivationTable")
    return activation, *preset_table(activation)


__all__ = ["ACTIVATIONS", "ActivationTable", "resolve_activation"]
