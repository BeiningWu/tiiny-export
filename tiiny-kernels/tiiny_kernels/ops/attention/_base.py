"""Shared base classes for attention operators and their pinned exponent table."""

from __future__ import annotations

from pathlib import Path

from ...kernel_op import KernelOp, PlannedKernelOp


class AttentionOp(KernelOp):
    """Base class for attention operators verified through KernelOp's strict recipe contract."""


class LutAttentionOp(AttentionOp):
    """KernelOp base verifying the attention exponent lookup table before binding."""

    def validate_bundle(self, directory: Path) -> None:
        from .binding import _require_attention_lut

        _require_attention_lut(directory, self.name)


class PlannedAttentionOp(LutAttentionOp, PlannedKernelOp):
    """Attention with a validated static plan and the shared exponent-table contract."""
