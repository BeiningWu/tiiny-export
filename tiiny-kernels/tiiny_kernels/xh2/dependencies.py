"""HDPL dependency discovery and validation for one kernel or archive build."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from ..recipe import _normalize_generated_headers
from . import sdk
from .bundle import sha
from .sources import unit_sources


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _headers(rule: str, source: str, *, generated_names: Collection[str] = ()) -> list[str]:
    """Read one compiler Make rule. Keep lexical paths so retargeted links are visible."""
    _, sep, rhs = rule.replace("\\\n", " ").partition(":")
    if not sep:
        raise ValueError("Missing dependency rule")
    paths = set()
    token: list[str] = []
    escaped = False
    for ch in rhs + " ":
        if escaped:
            token.append(ch)
            escaped = False
        elif ch == "\\":
            escaped = True
        elif ch.isspace():
            if token:
                paths.add("".join(token).replace("$$", "$"))
                token.clear()
        else:
            token.append(ch)
    if token or source not in paths:
        raise ValueError(f"Dependency rule missing {source}")
    paths.remove(source)
    allowed_relative = {os.path.normpath(name) for name in generated_names}
    external = []
    for path in paths:
        if os.path.isabs(path):
            external.append(path)
        elif os.path.normpath(path) not in allowed_relative:
            raise ValueError("Expected absolute header paths in HDPL dependency rule")
    return sorted(external)


def _inventory(root: str, cache_dir: Path) -> str | None:
    """Detect new higher-priority headers, including names absent from the last depfile."""
    names = []
    pending = [root]
    while pending:
        directory = pending.pop()
        try:
            entries = os.scandir(directory)
        except (FileNotFoundError, NotADirectoryError):
            continue
        with entries:
            for entry in entries:
                if entry.is_symlink():
                    # Directory links may hide changes outside this tree.
                    return None
                if entry.is_dir():
                    if entry.path != str(cache_dir):
                        # An empty subdirectory can make "sub/../cfg.h" reachable.
                        names.append(entry.path + os.sep)
                        pending.append(entry.path)
                else:
                    names.append(entry.path)
    return _digest(sorted(names))


def _search_dirs(flags: list[str]) -> list[str]:
    roots = []
    args = iter(flags)
    for arg in args:
        for option in ("-I", "-isystem", "-iquote", "-idirafter"):
            if arg.startswith(option):
                roots.append(arg[len(option) :] or next(args))
                break
    return roots


def _read_manifest(path: Path, digest) -> tuple[dict[str, str], str] | None:
    try:
        record = json.loads(path.read_bytes())
        files = record["files"]
        preprocessed = record["preprocessed_sha256"]
        if isinstance(files, dict) and record["checksum"] == _digest([path.stem, files, preprocessed]):
            if all(digest(name) == expected for name, expected in files.items()):
                return files, preprocessed
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return None


@dataclass(frozen=True)
class UnitDependencies:
    manifest: Path
    files: dict[str, str]
    key: str
    generated: tuple[tuple[str, str], ...] = ()

    def verify(self, depfile: Path, source: str) -> None:
        actual = _headers(depfile.read_text(), source, generated_names={name for name, _ in self.generated})
        if actual != sorted(self.files) or any(sha(Path(name)) != self.files[name] for name in actual):
            self.manifest.unlink(missing_ok=True)
            raise RuntimeError(f"HDPL dependencies changed during compilation of {source}")


class DependencyCache:
    """Share directory inventories and content hashes only within a single build."""

    def __init__(self, root: Path, tools: list):
        self.directory = root / "deps"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.tools = _digest([tools, sha(Path(__file__))])
        self._env = sdk.preprocess_env()
        self.environment = {k: self._env.get(k) for k in ("CPATH", "CPLUS_INCLUDE_PATH", "C_INCLUDE_PATH", "SDKROOT")}
        self.inventory = cache(lambda name: _inventory(name, root))
        self.digest = cache(lambda name: sha(Path(name)))

    def resolve(
        self,
        source: str,
        text: str,
        command: list[str],
        *,
        generated: Mapping[str, str] | None = None,
    ) -> UnitDependencies:
        gen_items = _normalize_generated_headers(generated or (), source=source)
        gen_names = {name for name, _ in gen_items}
        roots = _search_dirs(command)
        for key in ("CPATH", "CPLUS_INCLUDE_PATH", "C_INCLUDE_PATH"):
            if search_path := self.environment[key]:
                roots.extend(search_path.split(os.pathsep))
        trees = [self.inventory(r) if os.path.isabs(r) else None for r in roots]
        inputs = _digest([self.tools, self.environment, command, source, text, gen_items])
        key = _digest([inputs, trees])
        manifest = self.directory / f"{key}.json"
        reusable = None not in trees
        found = _read_manifest(manifest, self.digest) if reusable else None
        if found is not None:
            files, preprocessed = found
        else:
            with unit_sources(source, text, gen_items) as work:
                # __has_include can change emitted code without adding an entry to the depfile.
                # Capture both in one invocation. Suppress line markers containing temporary paths.
                depfile = work / (source.removesuffix(".cpp") + ".d")
                cmd = [*command, "-E", "-P", "-MD", "-MF", depfile.name, source]
                preprocessed = hashlib.sha256(subprocess.check_output(cmd, cwd=work, env=self._env)).hexdigest()
                rule = depfile.read_text()
            files = {name: self.digest(name) for name in _headers(rule, source, generated_names=gen_names)}
            if reusable:
                with tempfile.TemporaryDirectory(dir=self.directory) as tmp:
                    staged = Path(tmp) / "manifest"
                    checksum = _digest([key, files, preprocessed])
                    record = dict(files=files, preprocessed_sha256=preprocessed, checksum=checksum)
                    staged.write_text(json.dumps(record))
                    staged.replace(manifest)
        # An unrelated file in -I invalidates discovery, not the object or recipe.
        return UnitDependencies(manifest, files, key=_digest([inputs, files, preprocessed]), generated=gen_items)
