"""SDK-free literal include scanner for Kernel.key() and offline diagnostics."""

from __future__ import annotations

import hashlib
import os
import posixpath
import re
from collections.abc import Mapping
from pathlib import Path, PurePosixPath


_ANY_INCLUDE_RE = re.compile(r"^\s*#\s*(include(?:_next)?)\b([^\n]*)", re.MULTILINE)
_LITERAL_INCLUDE_RE = re.compile(r'^\s*([<"])([^>"]+)[>"]\s*$')
_HAS_INCLUDE_RE = re.compile(r"\b__has_include(?:_next)?\b")


class DynamicIncludeError(ValueError):
    """An include requires the compiler's preprocessor or its active search path."""


def _strip_comments(source: str) -> str:
    # Remove /* ... */ and // ... comments so commented-out #includes are not tracked.
    without_block = re.sub(r"/\*.*?\*/", "", source, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", "", without_block)


def _label_for(path: Path, include_dirs: tuple[Path, ...]) -> tuple[str, str]:
    for index, root in enumerate(include_dirs):
        try:
            return f"include[{index}]", path.relative_to(root).as_posix()
        except ValueError:
            continue
    raise DynamicIncludeError(f"Header outside declared include directories requires HDPL: {path}")


def _locate(target: str, delim: str, origin: Path | None, include_dirs: tuple[Path, ...]) -> Path | None:
    roots = (origin, *include_dirs) if delim == '"' and origin is not None else include_dirs
    for root in roots:
        candidate = root / target
        if candidate.is_file():
            return candidate
    return None


def _generated_path(target: str, origin: str, directories: set[str]) -> str | None:
    # HDPL can traverse "sub/../cfg.h" only when sub exists beside the includer.
    if posixpath.isabs(target):
        return None
    for part in posixpath.dirname(target).split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            if not origin:
                return None
            origin = posixpath.dirname(origin)
        else:
            origin = posixpath.join(origin, part)
            if origin not in directories:
                return None
    return posixpath.join(origin, posixpath.basename(target))


def resolve_includes(
    source: str,
    include_dirs: tuple[Path, ...],
    *,
    origin: Path | None = None,
    virtual_headers: Mapping[str, str] | None = None,
) -> list[tuple[str, str]]:
    """Return sorted (logical_name, sha256) pairs for every transitively included local header.

    Qualify ambiguous names with the search root index so trees remain relocatable.
    Computed includes and ambient search paths need HDPL resolution.
    """
    dirs = tuple(Path(p).resolve() for p in include_dirs)
    label_roots = (*dirs, origin) if origin is not None else dirs
    ambient = tuple(
        Path(root)
        for key in ("CPATH", "CPLUS_INCLUDE_PATH", "C_INCLUDE_PATH")
        if (value := os.getenv(key))
        for root in value.split(os.pathsep)
    )
    virtual = dict(virtual_headers or {})
    virtual_dirs = {str(parent) for name in virtual for parent in PurePosixPath(name).parents}
    seen: set[Path] = set()
    seen_virtual: set[str] = set()
    headers: list[tuple[str, str, str]] = []
    parents: dict[Path, Path] = {}

    def walk(text: str, current_origin: Path | None, current_vdir: str | None) -> None:
        text = _strip_comments(text)
        if "__has_include" in text and _HAS_INCLUDE_RE.search(text):
            raise DynamicIncludeError("__has_include requires the compiler's preprocessed output")
        for match in _ANY_INCLUDE_RE.finditer(text):
            directive, raw_arg = match.groups()
            raw_arg = raw_arg.strip()
            if directive == "include_next":
                raise DynamicIncludeError(f"#include_next requires a compiler depfile: #include_next {raw_arg}")
            literal = _LITERAL_INCLUDE_RE.match(raw_arg)
            if literal is None:
                raise DynamicIncludeError(
                    f"Non-literal #include directive cannot be statically cached without compiler depfile: "
                    f"#include {raw_arg}"
                )
            delim, target = literal.group(1), literal.group(2)
            if virtual and delim == '"' and current_origin is None:
                vpath = _generated_path(target, current_vdir or "", virtual_dirs)
                if vpath is not None and vpath in virtual:
                    if vpath not in seen_virtual:
                        content = virtual[vpath]
                        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
                        seen_virtual.add(vpath)
                        headers.append(("generated", vpath, digest))
                        vdir = posixpath.dirname(vpath)
                        walk(content, None, vdir)
                    continue
            path = _locate(target, delim, current_origin, dirs)
            if path is None:
                # The compiler owns SDK headers. If an environment path could
                # supply this name, only HDPL knows its priority and actual origin.
                if any(not root.is_absolute() or (root / target).is_file() for root in ambient):
                    raise DynamicIncludeError(f"Environment-dependent include requires HDPL: {target}")
                continue
            # HDPL searches quoted includes beside the link. Keep that lexical origin
            # for recursion and normalize only the directory for cycle detection.
            parent = path.parent
            if parent not in parents:
                parents[parent] = parent.resolve()
            identity = parents[parent] / path.name
            if identity in seen:
                continue
            content = path.read_bytes()
            digest = hashlib.sha256(content).hexdigest()
            seen.add(identity)
            headers.append((*_label_for(path, label_roots), digest))
            walk(content.decode("utf-8", errors="replace"), parent, None)

    walk(source, origin, "" if origin is None else None)
    # Keep existing portable keys for unambiguous trees. If names collide,
    # include every root, including those of the headers that selected them.
    if len({name for _, name, _ in headers}) == len(headers):
        return sorted((name, digest) for _, name, digest in headers)
    return sorted((f"{root}/{name}", digest) for root, name, digest in headers)
