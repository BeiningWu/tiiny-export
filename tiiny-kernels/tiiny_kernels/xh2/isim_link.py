"""Verified, content-addressed links of a single XH2 archive into a device binary."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

from . import sdk
from .bundle import VerifiedBundle, load_bundle, sha
from .dependencies import DependencyCache
from .isim_abi import launcher_base_source, thunk_source


@dataclass(frozen=True)
class LinkedKernel:
    """The validated archive and its linked XH2 executable."""

    bundle: VerifiedBundle
    bin_path: Path
    debug_elf_path: Path
    link_ms: float
    debug_symbols_path: Path | None = None

    @property
    def bundle_dir(self) -> Path:
        return self.bundle.directory

    @property
    def symbol(self) -> str:
        return self.bundle.info.symbol

    @property
    def ncore(self) -> int:
        return self.bundle.info.ncore

    @property
    def model_doc(self) -> dict:
        return self.bundle.model_doc

    @property
    def abi_doc(self) -> dict:
        return self.bundle.abi_doc


@lru_cache(maxsize=128)
def _elf_digest(path: Path, identity: tuple[int, ...]) -> str:
    # Cache only the large debug sidecar. Re-hash the archive and actual executable every run.
    return sha(path)


def _file_identity(path: Path) -> tuple[int, ...]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _valid_link(path: Path, names: tuple[str, ...]) -> bool:
    try:
        expected = json.loads((path / "checksums.json").read_bytes())
        if not isinstance(expected, dict) or set(expected) != set(names):
            return False
        for name in names:
            file = path / name
            digest = _elf_digest(file, _file_identity(file)) if name.endswith(".elf") else sha(file)
            if digest != expected[name]:
                return False
        return True
    except (OSError, ValueError):
        return False


def _check_kernel_sections(dump: str) -> None:
    """Check the final ELF. Only KERNEL reaches device memory in a direct link."""
    kernel_size = 0
    for line in dump.splitlines():
        fields = line.split()
        if len(fields) < 3 or not fields[0].isdigit():
            continue
        name = fields[1]
        if name == "KERNEL":
            kernel_size = int(fields[2], 16)
        elif name in (".got", ".got.plt") and int(fields[2], 16):
            raise ValueError(
                f"XH2 link left a nonempty {name} outside KERNEL. The device cannot load these pointers. "
                "Inspect llvm-objdump -r -C block.a for GOT relocations. Check static constexpr members "
                "passed by reference (for example to std::min) and use values instead."
            )
    if not kernel_size:
        raise ValueError("Expected a nonempty KERNEL section in the linked XH2 ELF")


def _link_commands(bundle: VerifiedBundle, debug: bool):
    flags = sdk.cc_flags(intrinsic_mode=False)
    arch = sdk.device_arch(flags)
    root = sdk.hdpl_root()
    dependencies = [
        root / f"lib/hdpl/crt0_{arch}.o",
        root / "share/hdpl/ldscripts/hmipu.ld",
        root / "lib/Primitive/libxh2_primitive_native_normal.a",
        root / f"lib/hdpl/libhdpl_device_{arch}.a",
        root / f"lib/hdpl/libclang_rt.builtins_{arch}.a",
    ]
    linker = Path(sdk.tool_path("hdpl-ld"))
    objdump = Path(sdk.tool_path("llvm-objdump"))
    ar = Path(sdk.tool_path("llvm-ar"))
    objcopy = Path(sdk.tool_path("llvm-objcopy"))
    commands = [
        [*flags, "--hdpl-device-only", *(["-g"] if debug else [])],
        [*flags, "--hdpl-device-only"],
        [str(ar), "rcs", "libthunk.a", "thunk.o"],
        [
            str(linker),
            f"--mcpu={arch}",
            f"--crt={dependencies[0]}",
            f"--linker-script={dependencies[1]}",
            "--lib=libthunk.a",
            f"--lib={bundle.directory / 'block.a'}",
            *(f"--lib={path}" for path in dependencies[2:]),
            "-o",
            "kernel.hbin",
        ],
        # Include inspection in the cache key so links made without this check are rebuilt once.
        [str(objdump), "-h", "kernel_entry.debug.elf"],
        [
            str(objcopy),
            "-O",
            "binary",
            "--only-section=KERNEL",
            "kernel_entry.debug.elf",
            "kernel.bin",
        ],
    ]
    paths = [Path(flags[0]), ar, linker, objdump, objcopy, *dependencies]
    lld = Path(sdk.tool_path("ld.lld"))
    if lld.is_file():
        paths.append(lld)
    if debug:
        paths.append(Path(__file__).with_name("debug.py"))
    fingerprint = [(str(p.resolve()), _file_identity(p)) for p in paths]
    return commands, fingerprint


_HOT_LINKS_LOCK = threading.Lock()
_HOT_LINKS: dict[tuple[Path, Path, bool, bool], tuple[tuple[tuple[int, ...], ...], LinkedKernel]] = {}


def _hot_link_identity(bundle_dir: Path, dest: Path, debug: bool) -> tuple[tuple[int, ...], ...] | None:
    try:
        items = [
            _file_identity(bundle_dir / "block.a"),
            _file_identity(bundle_dir / "model.json"),
            _file_identity(bundle_dir / "abi.json"),
            _file_identity(bundle_dir / "checksums.json"),
            _file_identity(dest / "kernel.bin"),
            _file_identity(dest / "kernel_entry.debug.elf"),
            _file_identity(dest / "thunk.cpp"),
            _file_identity(dest / "checksums.json"),
        ]
        lut = bundle_dir / "lut.npy"
        if lut.is_file():
            items.append(_file_identity(lut))
        if debug:
            items.append(_file_identity(dest / "debug_symbols.json"))
        return tuple(items)
    except OSError:
        return None


_HOT_LAUNCHERS_LOCK = threading.Lock()
_HOT_LAUNCHERS: dict[tuple, tuple[tuple[tuple[int, ...], ...], Path, str]] = {}


def _launcher_cache_root(fallback_root: Path) -> Path:
    override = os.environ.get("TIINY_KERNELS_LAUNCHER_CACHE", "").strip()
    if override:
        candidate = Path(override).expanduser().resolve()
    else:
        cache_home = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        candidate = (cache_home / "tiiny-kernels" / "isim" / "_launchers").resolve()
    try:
        candidate.mkdir(parents=True, exist_ok=True)
        return candidate
    except OSError:
        fallback = fallback_root / "_launchers"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def _ensure_launcher(
    root: Path, rv0_only: bool, debug: bool, compile_cmd: list[str], fingerprint: list[tuple[str, tuple[int, ...]]]
) -> tuple[Path, str]:
    import fcntl

    launchers = _launcher_cache_root(root)
    hot_key = (launchers, rv0_only, debug, tuple(compile_cmd), tuple(fingerprint))
    with _HOT_LAUNCHERS_LOCK:
        cached = _HOT_LAUNCHERS.get(hot_key)
    if cached is not None:
        ident, obj_path, cached_digest = cached
        try:
            if (_file_identity(obj_path), _file_identity(obj_path.with_name("checksums.json"))) == ident:
                return obj_path, cached_digest
        except OSError:
            pass

    base_source = launcher_base_source(rv0_only=rv0_only)
    dependencies = DependencyCache(launchers, fingerprint).resolve("launcher.cpp", base_source, compile_cmd)
    key = ["launcher_v1", rv0_only, debug, dependencies.key, compile_cmd, fingerprint]
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    dest = launchers / digest
    names = ("launcher.o", "launcher.cpp")
    with (launchers / f"{digest}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not _valid_link(dest, names):
            with tempfile.TemporaryDirectory(dir=launchers) as tmp:
                stage = Path(tmp)
                (stage / "launcher.cpp").write_text(base_source)
                cmd = list(compile_cmd)
                if debug:
                    cmd.insert(1, f"-fdebug-prefix-map={stage}={dest}")
                sdk.run_tool([*cmd, "-MD", "-MF", "launcher.d", "-c", "launcher.cpp", "-o", "launcher.o"], stage)
                dependencies.verify(stage / "launcher.d", "launcher.cpp")
                published = stage / "publish"
                published.mkdir()
                for name in names:
                    (stage / name).rename(published / name)
                (published / "checksums.json").write_text(json.dumps({name: sha(published / name) for name in names}))
                if dest.exists():
                    dest.rename(stage / "invalid")
                published.rename(dest)
    obj_path = dest / "launcher.o"
    try:
        ident = (_file_identity(obj_path), _file_identity(obj_path.with_name("checksums.json")))
        with _HOT_LAUNCHERS_LOCK:
            _HOT_LAUNCHERS[hot_key] = (ident, obj_path, digest)
    except OSError:
        pass
    return obj_path, digest


def link_bundle(
    bundle_dir: str | Path, work_dir: str | Path, *, debug: bool = False, rv0_only: bool = False
) -> LinkedKernel:
    """Verify before cache lookup. Serialize publishers of the same key across local workers."""
    import fcntl

    bundle_path = Path(bundle_dir).expanduser().resolve()
    root = Path(work_dir).expanduser().resolve()
    hot_key = (bundle_path, root, debug, rv0_only)
    with _HOT_LINKS_LOCK:
        cached = _HOT_LINKS.get(hot_key)
    if cached is not None:
        ident, linked = cached
        if _hot_link_identity(bundle_path, linked.bin_path.parent, debug) == ident:
            return replace(linked, link_ms=0.0)

    bundle = load_bundle(bundle_dir)
    if rv0_only and not bundle.info.rv0_safe:
        raise ValueError(f"{bundle.info.symbol}: rv0_only requires a kernel declared rv0_safe=True")
    thunk_src = thunk_source(bundle.info.symbol)
    commands, fingerprint = _link_commands(bundle, debug)
    compile_cmd, thunk_cmd, ar_cmd, link_cmd, inspect_cmd, copy_cmd = commands
    root.mkdir(parents=True, exist_ok=True)
    launcher_obj, launcher_digest = _ensure_launcher(root, rv0_only, debug, compile_cmd, fingerprint)
    key = ["thunk_v1", bundle.digest, launcher_digest, thunk_src, commands, fingerprint]
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    dest = root / digest
    names = ("kernel.bin", "kernel_entry.debug.elf", "thunk.cpp") + (("debug_symbols.json",) if debug else ())
    elapsed = 0.0
    with (root / f"{digest}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not _valid_link(dest, names):
            start = time.perf_counter()
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                stage = Path(tmp)
                (stage / "thunk.cpp").write_text(thunk_src)
                sdk.run_tool([*thunk_cmd, "-c", "thunk.cpp", "-o", "thunk.o"], stage)
                sdk.run_tool(ar_cmd, stage)
                sdk.run_tool([*link_cmd, str(launcher_obj), f"--output-dir={stage}"], stage)
                _check_kernel_sections(subprocess.check_output(inspect_cmd, cwd=stage, text=True))
                sdk.run_tool(copy_cmd, stage)
                if debug:
                    from .debug import build_debug_symbols

                    build_debug_symbols(stage / names[1], stage / "debug_symbols.json")
                published = stage / "publish"
                published.mkdir()
                for name in names:
                    (stage / name).rename(published / name)
                checksums = {name: sha(published / name) for name in names}
                (published / "checksums.json").write_text(json.dumps(checksums))
                if dest.exists():
                    dest.rename(stage / "invalid")
                published.rename(dest)
            elapsed = (time.perf_counter() - start) * 1000
    symbols = dest / "debug_symbols.json" if debug else None
    linked = LinkedKernel(bundle, dest / "kernel.bin", dest / "kernel_entry.debug.elf", elapsed, symbols)
    ident = _hot_link_identity(bundle_path, dest, debug)
    if ident is not None:
        with _HOT_LINKS_LOCK:
            _HOT_LINKS[hot_key] = (ident, linked)
    return linked
