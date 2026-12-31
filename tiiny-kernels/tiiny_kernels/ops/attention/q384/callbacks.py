"""Load pure C++ Q384 steady-state and paired callback translation units."""

from collections.abc import Iterator
from pathlib import Path


_ROOT = Path(__file__).resolve().parent


def render_callbacks() -> str:
    return (_ROOT / "steady.cpp").read_text()


def paired_sources() -> Iterator[tuple[str, str]]:
    """Keep independent SM constants per translation unit. The left tail uses the normal entry."""
    for role in ("left", "right"):
        yield role, (_ROOT / f"{role}.cpp").read_text()
