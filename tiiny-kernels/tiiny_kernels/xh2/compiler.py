"""HDPL multi-TU compilation, include-aware caching and bundle publication."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from . import include_dir, rvv, sdk
from .bundle import sha, verify, write_manifest
from .dependencies import DependencyCache, UnitDependencies
from .includes import DynamicIncludeError, resolve_includes
from .odr import list_archive_members, verify_archive_file, verify_archive_symbols
from .rvv import _should_check_rvv as _should_check_rvv
from .rvv import check_rvv as check_rvv
from .sources import publish_sources, source_dir, unit_sources
from .target import COMPAT_VERSION


if TYPE_CHECKING:
    from ..recipe import Kernel, TranslationUnit


def _effective_include_dirs(unit: TranslationUnit) -> tuple[Path, ...]:
    default_inc = include_dir()
    if default_inc in unit.include_dirs:
        return unit.include_dirs
    return (*unit.include_dirs, default_inc)


def _command(unit: TranslationUnit, flags: list[str], symbol: str | None = None) -> list[str]:
    cmd = [*flags]
    for directory in _effective_include_dirs(unit):
        cmd.extend(("-I", str(directory)))
    cmd.extend([*unit.define_flags(), "--hdpl-device-only"])
    if unit.is_entry:
        if not symbol:
            raise ValueError("Entry translation unit requires a linker symbol")
        cmd.append(f"-DTIINY_ENTRY={symbol}")
    return cmd


def _resolve(
    units: tuple[TranslationUnit, ...], flags: list[str], root: Path, tools: list
) -> dict[str, UnitDependencies]:
    deps = DependencyCache(root, tools)
    # The final symbol embeds the bundle key. Check the probe against the actual .d when compiling.
    return {
        u.name: deps.resolve(
            f"{u.name}.cpp",
            u.source,
            _command(u, flags, "__tiiny_dep_probe"),
            generated=dict(u.generated_headers),
        )
        for u in units
    }


def cache_key(kernel: Kernel, tools: list) -> str:
    """SDK-free recipe fingerprint. Device builds use HDPL dependency manifests instead."""
    units = []
    for u in kernel.translation_units:
        includes = resolve_includes(
            u.source,
            _effective_include_dirs(u),
            virtual_headers=dict(u.generated_headers),
        )
        entry: tuple = (u.name, u.source, u.defines, u.is_entry, includes)
        if u.generated_headers:
            entry = (*entry, u.generated_headers)
        units.append(entry)
    return _bundle_key(kernel, tools, units)


def _bundle_key(kernel: Kernel, tools: list, units: list) -> str:
    fields = [
        kernel.name,
        units,
        kernel.metadata("entry"),
        tools,
        sha(kernel.dependency) if kernel.dependency else None,
        hashlib.sha256(kernel.lut).hexdigest()
        if isinstance(kernel.lut, bytes)
        else sha(kernel.lut)
        if kernel.lut
        else None,
    ]
    if kernel.rv0_safe:
        fields.append(("rv0_safe", True))
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def implementation_key(kernel: Kernel, resolved: dict[str, UnitDependencies] | None = None) -> str:
    """Identify a recipe independently of its stage alias and the archive's own symbol."""
    try:
        return kernel.key([])
    except DynamicIncludeError:
        # Only a real preprocessor can tell which headers a computed include selected.
        if resolved is None:
            flags, tools = hdpl_toolchain_fingerprint()
            with tempfile.TemporaryDirectory() as tmp:
                resolved = _resolve(kernel.translation_units, flags, Path(tmp), tools)
        return _bundle_key(kernel, [], [unit.key for unit in resolved.values()])


def archive_metadata(
    kernel: Kernel, symbol: str, *, recipe_sha256: str | None = None, rvv_audit: str | None = None
) -> dict:
    """Keep provenance in the checksummed model document, outside the SDK's port ABI."""
    metadata = kernel.metadata(symbol)
    metadata["model.json"]["tiiny_kernel"] = {
        "name": kernel.name,
        "recipe_sha256": recipe_sha256 or implementation_key(kernel),
        "compat_version": COMPAT_VERSION,
    }
    if kernel.rv0_safe:
        metadata["model.json"]["tiiny_kernel"]["rv0_safe"] = True
    if rvv_audit is not None:
        metadata["model.json"]["tiiny_kernel"]["rvv_audit"] = rvv_audit
    return metadata


def hdpl_toolchain_fingerprint() -> tuple[list[str], list]:
    """Return (compiler_flags, cache_fingerprint) from the active Tiiny IR XH2 toolchain."""
    flags = sdk.cc_flags(intrinsic_mode=False)
    headers = sdk.hdpl_root() / "include/Primitive"
    fingerprint = [
        sdk.tools_fingerprint(),
        flags,
        sha(Path(__file__)),
        sha(Path(__file__).with_name("sources.py")),
        sha(Path(__file__).with_name("rvv.py")),
        [(str(p.relative_to(headers)), p.stat().st_mtime_ns, p.stat().st_size) for p in sorted(headers.rglob("*.h"))],
    ]
    return flags, fingerprint


def compile_unit(
    unit: TranslationUnit,
    work: Path,
    flags: list[str],
    *,
    output_name: str,
    symbol: str | None = None,
    obj_cache: Path | None = None,
    dependencies: UnitDependencies | None = None,
    debug_src_dst: Path | None = None,
) -> Path:
    """Compile one TranslationUnit in an isolated directory to `work / output_name`."""
    target = work.resolve() / output_name
    target.parent.mkdir(parents=True, exist_ok=True)
    cached = None
    if obj_cache is not None and not unit.is_entry:
        if dependencies is None:
            raise ValueError("Object caching requires resolved dependencies")
        obj_cache.mkdir(parents=True, exist_ok=True)
        key = dependencies.key
        cached = obj_cache / f"{key}.o"
        if cached.is_file():
            shutil.copyfile(cached, target)
            return target

    src_name = f"{unit.name}.cpp"
    with unit_sources(src_name, unit.source, unit.generated_headers) as unit_dir:
        cmd = _command(unit, flags, symbol)
        if debug_src_dst is not None:
            cmd.append(f"-fdebug-prefix-map={unit_dir}={debug_src_dst}")
        depfile = unit_dir / f"{unit.name}.d"
        if dependencies is not None:
            cmd.extend(["-MD", "-MF", depfile.name])
        sdk.run_tool([*cmd, "-c", src_name, "-o", str(target)], unit_dir)
        if dependencies is not None:
            dependencies.verify(depfile, src_name)

    if cached is not None:
        with tempfile.TemporaryDirectory(dir=obj_cache) as tmp:
            staged = Path(tmp) / "object"
            shutil.copyfile(target, staged)
            staged.replace(cached)
    return target


def _extract_archive(archive: Path | None, work: Path) -> list[str]:
    if archive is None:
        return []
    members = list_archive_members(archive)
    sdk.run_tool(["llvm-ar", "x", archive.resolve()], work)
    return members


def _pack_archive(work: Path, members: list[str], destination: Path, *, strict_odr: bool) -> None:
    verify_archive_symbols(work, members, strict_weak=strict_odr)
    sdk.run_tool(["llvm-ar", "rcs", destination.resolve(), *members], work)


def compile_archive_units(
    units: tuple[TranslationUnit, ...],
    archive_path: Path,
    *,
    base_archive: Path | None = None,
    obj_cache: Path | None = None,
    strict_odr: bool = False,
) -> Path:
    """Compile a sequence of non-entry TranslationUnits into a verified static device archive (.a)."""
    names = [u.name for u in units]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate translation unit names in compile_archive_units")
    flags, fingerprint = hdpl_toolchain_fingerprint()
    resolved = _resolve(units, flags, obj_cache.resolve(), fingerprint) if obj_cache is not None else {}
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=archive_path.parent) as tmp:
        work = Path(tmp).resolve()
        members = _extract_archive(base_archive, work)
        for unit in units:
            obj_name = f"{unit.name}.device.o"
            if obj_name in members:
                raise ValueError(f"Archive member collides with translation unit: {obj_name}")
            compile_unit(
                unit,
                work,
                flags,
                output_name=obj_name,
                obj_cache=obj_cache,
                dependencies=resolved.get(unit.name),
            )
            members.append(obj_name)
        staged = work / "block.a"
        _pack_archive(work, members, staged, strict_odr=strict_odr)
        staged.replace(archive_path)
    return archive_path


def _compile_archive(
    kernel: Kernel,
    units: tuple[TranslationUnit, ...],
    work: Path,
    out: Path,
    flags: list[str],
    symbol: str,
    *,
    obj_cache: Path | None = None,
    resolved: dict[str, UnitDependencies],
    rvv_audit: str | None,
    debug_src_root: Path | None = None,
    strict_odr: bool = False,
) -> None:
    objects = _extract_archive(kernel.dependency, work)
    compiled: list[str] = []
    for unit in units:
        if unit.is_entry:
            # A binary kernel used as a block library already has its own entry.o.
            obj_name = "entry.o" if "entry.o" not in objects else f"{symbol}.o"
        else:
            obj_name = f"{unit.name}.o"
        if obj_name in objects or obj_name in compiled:
            raise ValueError(f"Archive member collides with translation unit: {obj_name}")
        compile_unit(
            unit,
            work,
            flags,
            output_name=obj_name,
            symbol=symbol if unit.is_entry else None,
            obj_cache=obj_cache,
            dependencies=resolved[unit.name],
            debug_src_dst=source_dir(debug_src_root, unit, units) if debug_src_root is not None else None,
        )
        compiled.append(obj_name)

    _pack_archive(work, [*compiled, *objects], out / "block.a", strict_odr=strict_odr)
    rvv.audit_archive(out / "block.a", rvv_audit, entry_symbol=symbol)
    publish_sources(units, out, debug=debug_src_root is not None)
    if isinstance(kernel.lut, bytes):
        (out / "lut.npy").write_bytes(kernel.lut)
    elif kernel.lut:
        shutil.copyfile(kernel.lut, out / "lut.npy")


def compile_kernel(kernel: Kernel, cache: Path, *, debug: bool = False, strict_odr: bool = False) -> Path:
    cache.mkdir(parents=True, exist_ok=True)
    flags, fingerprint = hdpl_toolchain_fingerprint()
    units = kernel.translation_units
    resolved = _resolve(units, flags, cache, fingerprint)
    recipe_sha256 = implementation_key(kernel, resolved)
    rvv_audit = rvv.audit_policy(kernel, units, resolved)
    # The portable recipe also covers local headers hidden behind inactive preprocessor branches.
    fields = [
        recipe_sha256,
        COMPAT_VERSION,
        kernel.op_kind,
        rvv_audit,
        fingerprint,
        [unit.key for unit in resolved.values()],
    ]
    if len(units) > 1 or kernel.dependency:
        # Audit changes invalidate archives while keeping the per-TU objects reusable.
        fields.append(("audit", sha(Path(__file__).with_name("elf.py")), sha(Path(__file__).with_name("odr.py"))))
    if debug:
        fields.append(("debug", True))
    key = hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()
    dst = cache / key
    # Give profiles with identical ports distinct names in SDK reports and disassembly.
    tag = kernel.name + "_" if kernel.name.isascii() and kernel.name.isidentifier() else ""
    symbol = "sdk_part_" + tag + key
    metadata = archive_metadata(kernel, symbol, recipe_sha256=recipe_sha256, rvv_audit=rvv_audit)
    published = False
    if not dst.exists():
        obj_cache = cache / "objects" if not debug and len(units) > 1 else None
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            work = Path(tmp)
            out = work / "bundle"
            out.mkdir()
            compile_flags = [*flags, "-g"] if debug else flags
            _compile_archive(
                kernel,
                units,
                work,
                out,
                compile_flags,
                symbol,
                obj_cache=obj_cache,
                resolved=resolved,
                rvv_audit=rvv_audit,
                debug_src_root=(dst / "src") if debug else None,
                strict_odr=strict_odr,
            )
            write_manifest(out, metadata)
            try:
                out.rename(dst)
                published = True
            except OSError:
                # A concurrent worker may have published the same key first.
                if not dst.is_dir():
                    raise
    verify(dst, metadata, lut=kernel.lut is not None)
    if not published:
        # This also covers a concurrent publisher winning the rename race.
        if strict_odr:
            verify_archive_file(dst / "block.a", strict_weak=True)
        publish_sources(units, dst, debug=debug)
    return dst
