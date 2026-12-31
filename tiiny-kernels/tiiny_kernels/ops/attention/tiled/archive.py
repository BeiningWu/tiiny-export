"""Compile Q384/Q128 windows and callbacks into TranslationUnits or standalone archives."""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Iterable
from itertools import chain
from pathlib import Path

from ....recipe import TranslationUnit
from ....xh2.bundle import sha
from ....xh2.compiler import compile_archive_units, compile_unit, hdpl_toolchain_fingerprint
from ..profile import Q384_PROFILE
from ..q128 import window_sources
from ..q384.boundary import boundary_sources
from ..q384.callbacks import paired_sources, render_callbacks
from ..q384.headers import include_dirs as q384_include_dirs
from ..window_plan import support_config
from .manifest import publish, read_layout


def _block_units(
    sources: Iterable[tuple[str, str]], *, capacity: int, split_kv: bool, gqa_group: int
) -> tuple[TranslationUnit, ...]:
    config = support_config(capacity=capacity, split_kv=split_kv, gqa_group=gqa_group)
    headers = (config.as_tuple(),)
    defines = (("SPLIT_KV", "1"),) if split_kv else ()
    # Kernel.translation_units appends the entry's include roots. Include both
    # here so dense and sparse recipes share the exact same block object keys.
    dirs = (*q384_include_dirs(), Path(__file__).resolve().parent.parent / "sparse")
    return tuple(
        TranslationUnit(
            name=name,
            source=f'#include "{config.filename}"\n{source}',
            defines=defines,
            include_dirs=dirs,
            generated_headers=headers,
        )
        for name, source in sources
    )


def base_units(
    *, capacity: int = Q384_PROFILE.capacity, split_kv: bool = False, gqa_group: int = 1
) -> tuple[TranslationUnit, ...]:
    """Return the 12 Q384/Q128 boundary TranslationUnits for a given KV capacity."""
    return _block_units(
        chain(boundary_sources(), window_sources()), capacity=capacity, split_kv=split_kv, gqa_group=gqa_group
    )


def callback_units(
    *,
    capacity: int = Q384_PROFILE.capacity,
    include_paired: bool = True,
    split_kv: bool = False,
    gqa_group: int = 1,
) -> tuple[TranslationUnit, ...]:
    """Return steady-state and paired left/right callback TranslationUnits."""
    sources = [("steady", render_callbacks())]
    if include_paired:
        sources.extend(paired_sources())
    return _block_units(sources, capacity=capacity, split_kv=split_kv, gqa_group=gqa_group)


def tiled_units(
    *, capacity: int = Q384_PROFILE.capacity, split_kv: bool = False, gqa_group: int = 1
) -> tuple[TranslationUnit, ...]:
    """Return all supporting TranslationUnits (base + callbacks) for tiled Q384/Q128 attention."""
    return (
        *base_units(capacity=capacity, split_kv=split_kv, gqa_group=gqa_group),
        *callback_units(capacity=capacity, split_kv=split_kv, gqa_group=gqa_group),
    )


def build_base(destination: Path, *, capacity: int = Q384_PROFILE.capacity) -> None:
    """Compile the Q384 and Q128 boundary kernels from source into a verified base archive."""
    units = base_units(capacity=capacity)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / "base.a"
        compile_archive_units(units, staged)
        publish(staged, destination, "base", capacity=capacity)


def build_callbacks(output: Path, *, base: Path | None = None) -> Path:
    """Compile steady.o and optionally append it (plus paired units) to a verified base archive."""
    capacity = Q384_PROFILE.capacity
    if base is not None:
        capacity = read_layout(base, "base").capacity
        digest = sha(base)

    out = output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    units = callback_units(capacity=capacity, include_paired=base is not None)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        work = Path(tmp)
        if base is None:
            flags, _ = hdpl_toolchain_fingerprint()
            artifact = compile_unit(units[0], work, flags, output_name="steady.o")
        else:
            verified_base = work / "verified_base.a"
            shutil.copyfile(base, verified_base)
            if sha(verified_base) != digest:
                raise ValueError("Q384 base changed during compilation")
            artifact = compile_archive_units(units, work / "block.a", base_archive=verified_base)
        destination = out / artifact.name
        publish(
            artifact,
            destination,
            "blocks" if base is not None else "callbacks",
            capacity=capacity,
        )
        return destination
