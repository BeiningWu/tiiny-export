"""Multi-unit recipes for the D64, D256 and resident cross-attention schedules."""

from __future__ import annotations

from pathlib import Path

from ...kernel_op import KernelPlan
from ...recipe import Kernel, TranslationUnit
from ...spec import KernelSpec
from ...xh2.config_gen import ConfigHeader
from ...xh2.resources import SmLayout
from .profile import exponent_table


_ROOT = Path(__file__).resolve().parent
_INCLUDE_DIRS = (_ROOT, _ROOT / "q384", _ROOT / "tiled")


def dimension_plan(
    spec: KernelSpec,
    *,
    family: str,
    variant: str,
    sm: SmLayout,
    inputs: tuple[str, ...],
    constants: tuple[tuple[str, str, str], ...],
) -> KernelPlan:
    """Freeze the caller ABI, geometry and byte layout together before reading device sources."""
    config = ConfigHeader.from_spec(
        spec,
        filename=f"{family}_config_gen.h",
        namespace=family,
        entry_scoped=False,
        input_names=inputs,
        constants=constants,
        sm=sm,
    )
    return KernelPlan(spec, config=config, variant=variant)


def build_attention(
    plan: KernelPlan,
    csrc: Path,
    blocks: tuple[tuple[str, str], ...],
    *,
    entry: str = "entry.cpp",
    block_constant: str | None = None,
) -> Kernel:
    """Share the full plan or project just the SM and stride needed by a reusable block."""
    if block_constant is None:
        units = tuple(plan.unit_from_file(csrc / source, name=name) for name, source in blocks)
    else:
        # Block code sees compile-time values, never an instance of the entry's Config type.
        config = plan.config
        if config is None:
            raise ValueError("A block projection requires a generated configuration")
        (constant,) = (field for field in config.constants if field[1] == block_constant)
        header = ConfigHeader(
            filename=config.filename,
            namespace=config.namespace,
            struct_name=config.struct_name,
            role_isolated=True,
            constants=(constant,),
            sm=plan.sm,
        ).as_tuple()
        units = tuple(
            TranslationUnit.from_file(name, csrc / source, generated_headers=(header,)) for name, source in blocks
        )
    return plan.from_file(
        csrc / entry,
        lut=exponent_table(),
        units=units,
        include_dirs=_INCLUDE_DIRS,
        op_kind="attention",
    )
