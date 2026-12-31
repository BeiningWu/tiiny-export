"""Stage a translation unit for HDPL and retain reproducible source copies."""

from __future__ import annotations

import tempfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from ..recipe import TranslationUnit


@contextmanager
def unit_sources(filename: str, text: str, headers: tuple[tuple[str, str], ...]) -> Iterator[Path]:
    """Give the preprocessor and compiler the same private source tree."""
    with tempfile.TemporaryDirectory(prefix="tk-tu-") as tmp:
        # Quoted ../includes search the source's parent before -I. Keep that
        # parent private too, even when TMPDIR points at a caller's workspace.
        work = Path(tempfile.mkdtemp(dir=tmp)).resolve()
        for name, content in headers:
            path = work / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        (work / filename).write_text(text, encoding="utf-8")
        yield work


def source_dir(root: Path, unit: TranslationUnit, units: Sequence[TranslationUnit]) -> Path:
    """Preserve flat paths for single-unit bundles and isolate each multi-unit source."""
    return root if len(units) == 1 else root / unit.name


def _publish(path: Path, text: str) -> None:
    """Repair missing or damaged copies atomically on a cache hit."""
    data = text.encode("utf-8")
    if path.is_file() and path.read_bytes() == data:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "source"
        staged.write_bytes(data)
        staged.replace(path)


def publish_sources(units: Sequence[TranslationUnit], out: Path, *, debug: bool) -> None:
    """Publish generated headers and the exact source paths named by DWARF."""
    for unit in units:
        if not debug and not unit.generated_headers:
            continue
        src = source_dir(out / "src", unit, units) if debug else None
        if src is not None:
            _publish(src / f"{unit.name}.cpp", unit.source)
        generated = source_dir(out / "generated", unit, units)
        for name, content in unit.generated_headers:
            _publish(generated / name, content)
            if src is not None:
                _publish(src / name, content)
