"""Archive member checks and XH2 weak-definition comparisons."""

from __future__ import annotations

import subprocess
import tempfile
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from . import sdk
from .elf import Block, Definition, inspect_object


@dataclass(frozen=True)
class WeakSymbolConflict:
    """One divergent or unverifiable pair of weak definitions in an archive."""

    symbol: str
    first_member: str
    second_member: str
    detail: str


def list_archive_members(archive: Path) -> list[str]:
    """Return unique object filenames safe to extract into one build directory."""
    names = subprocess.check_output([sdk.tool_path("llvm-ar"), "t", archive], text=True).splitlines()
    if len(set(names)) != len(names) or any(Path(n).name != n or not n.endswith(".o") for n in names):
        raise ValueError(f"Invalid archive members in {archive}")
    return names


def _difference(first: Definition, second: Definition) -> str | None:
    if first.kind != second.kind:
        return f"symbol type {first.kind} vs {second.kind}"

    # Pair each local object once in both directions. This preserves sharing and
    # cycles without comparing TU-specific section indices, names or addresses.
    forward = {first.root: second.root}
    reverse = {second.root: first.root}
    pending = [(first.root, second.root, "definition")]
    while pending:
        left, right, where = pending.pop()
        if reason := left.unresolved or right.unresolved:
            return f"cannot verify {where} ({reason})"
        if left.size != right.size:
            return f"{where} size {left.size} vs {right.size} bytes"
        if left.digest != right.digest:
            return f"{where} differs ({left.size} bytes, {left.digest[:16]} vs {right.digest[:16]})"
        if len(left.refs) != len(right.refs):
            return f"{where} relocation count {len(left.refs)} vs {len(right.refs)}"
        for a, b in zip(left.refs, right.refs):
            site = f"relocation at +0x{a.offset:x}"
            if (a.offset, a.kind, a.addend) != (b.offset, b.kind, b.addend):
                return f"{site} differs in offset, type or addend"
            x, y = a.target, b.target
            if not isinstance(x, Block) or not isinstance(y, Block):
                if x != y:
                    return f"{site} refers to different symbols"
            elif x in forward or y in reverse:
                if forward.get(x) is not y:
                    return f"{site} has a different local alias"
            else:
                forward[x], reverse[y] = y, x
                pending.append((x, y, f"local target of {site}"))
    return None


def verify_archive_symbols(
    work: Path,
    objects: Sequence[str],
    *,
    strict_weak: bool = False,
) -> tuple[WeakSymbolConflict, ...]:
    """Reject duplicate members/strong symbols and report or reject divergent weak definitions."""
    seen_members: set[str] = set()
    for obj in objects:
        if obj in seen_members:
            raise ValueError(f"Duplicate archive member: {obj!r}")
        seen_members.add(obj)
    if len(objects) <= 1:
        return ()

    strong_defs: dict[str, list[str]] = {}
    weak_defs: dict[str, list[tuple[str, Definition]]] = {}
    for obj in objects:
        strong, weak = inspect_object(work / obj)
        for sym in strong:
            strong_defs.setdefault(sym, []).append(obj)
        for sym, definition in weak.items():
            weak_defs.setdefault(sym, []).append((obj, definition))

    for sym, owners in sorted(strong_defs.items()):
        if len(owners) > 1:
            raise ValueError(f"Duplicate strong symbol {sym!r} across archive members: {', '.join(owners)}")

    conflicts: list[WeakSymbolConflict] = []
    for sym, owners in sorted(weak_defs.items()):
        ref_obj, ref = owners[0]
        for obj, definition in owners[1:]:
            if detail := _difference(ref, definition):
                if strict_weak:
                    raise ValueError(f"ODR conflict in archive: weak symbol {sym!r} in {ref_obj} vs {obj} ({detail})")
                conflicts.append(WeakSymbolConflict(sym, ref_obj, obj, detail))
                warnings.warn(
                    f"Divergent weak/COMDAT symbol {sym!r} in archive ({ref_obj} vs {obj}: {detail})",
                    RuntimeWarning,
                    stacklevel=2,
                )
    return tuple(conflicts)


def verify_archive_file(archive: Path, *, strict_weak: bool = False) -> tuple[WeakSymbolConflict, ...]:
    """Extract an archive to a temp dir and audit its members and symbol definitions."""
    members = list_archive_members(archive)
    if len(members) <= 1:
        return ()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        sdk.run_tool(["llvm-ar", "x", archive.resolve()], work)
        return verify_archive_symbols(work, members, strict_weak=strict_weak)
