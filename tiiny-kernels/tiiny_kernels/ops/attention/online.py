"""Shared static contract for the RVV reference and experimental TE online attention."""

from __future__ import annotations

from ...kernel_op import KernelPlan
from ...spec import KernelSpec
from ...xh2.config_gen import ConfigHeader
from ...xh2.resources import SmLayout
from .profile import LUT_HEADER, Q384_PROFILE, dense_ports


def online_plan(
    name: str,
    heads: int,
    capacity: int,
    *,
    parallel_heads: int,
    rows: int,
    sm: SmLayout,
    variant: str,
    namespace: str,
    constants: tuple[tuple[str, str, str], ...] = (),
    lut: bool = False,
) -> KernelPlan:
    if type(heads) is not int or not 0 < heads <= Q384_PROFILE.heads or heads % parallel_heads:
        raise ValueError(f"heads must be a positive multiple of {parallel_heads} up to {Q384_PROFILE.heads}")
    if type(capacity) is not int or not 256 <= capacity <= Q384_PROFILE.capacity or capacity % 256:
        raise ValueError("capacity must be a multiple of 256 between 256 and 63488")
    inputs, output = dense_ports(heads, capacity)
    spec = KernelSpec(name, inputs, output, lut_header=LUT_HEADER if lut else None)
    config = ConfigHeader.from_spec(
        spec,
        filename=f"{variant}_config_gen.h",
        namespace=namespace,
        input_names=("Query", "Key", "Value", "Mask", "Length"),
        sm=sm,
        constants=(
            ("int", "Heads", str(heads)),
            ("int", "Capacity", str(capacity)),
            ("int", "Rows", str(rows)),
            ("int", "Width", str(Q384_PROFILE.width)),
            *constants,
        ),
    )
    return KernelPlan(spec, config=config, variant=variant)
