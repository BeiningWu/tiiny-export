"""Deterministic XH2 SiLU lookup table backed by tiiny_kernels.xh2.lut."""

from ...xh2.lut import preset_table
from ...xh2.lut import silu_payload as payload


def table_bytes() -> bytes:
    return preset_table("silu")[0]


def lookup_table() -> tuple[bytes, dict]:
    return preset_table("silu")


__all__ = ["lookup_table", "payload", "table_bytes"]
