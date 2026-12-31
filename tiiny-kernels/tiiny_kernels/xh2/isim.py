"""Direct standalone XH2 kernel runner backed by ISIM's ``libriscv.so``.

Links a compiled ``tiiny-kernels`` bundle (``block.a`` + ``model.json`` + ``abi.json``
+ optional ``lut.npy``) directly with ``hdpl-ld`` into a flat device binary and runs it
via ``sim_hm_ipu_*`` without ``tir.prepare``, ``output.hmm``, or ``tcim_lite``.
"""

from __future__ import annotations

import copy
import ctypes.util
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..kernel_op import KernelOp, as_kernel
from ..recipe import Kernel
from . import isim_worker, target
from .isim_abi import DeviceBufferRef, _port_dtype, prepare_launch_buffers, unpack_port
from .isim_link import LinkedKernel, link_bundle
from .isim_worker import SimSession


if TYPE_CHECKING:
    import numpy as np

    from .debug import MacroTraceReport


@dataclass(frozen=True)
class PipeStat:
    """Aggregated per-engine cycle statistics returned by xh2-sim profiling."""

    name: str
    total_cycles: int
    max_tile_cycles: int
    min_tile_cycles: int
    cmd_count: int
    active_tiles: int


@dataclass(frozen=True)
class SimDiagnostic:
    """Structured diagnostic event reported by xh2-sim."""

    kind: str
    severity: str
    device_id: int
    tile_id: int
    proc_id: int
    pc: int
    addr_begin: int
    addr_end: int
    detail: str


@dataclass(frozen=True)
class SimTraceEvent:
    """Single simulated engine execution interval returned by xh2-sim ABI v4."""

    tile_id: int
    proc_id: int
    engine: str
    flags: int
    issue_cycle: int
    start_cycle: int
    end_cycle: int
    work_units: int
    subname: str


class DeviceBuffer:
    """Handle to a GM-resident kernel output owned by an active SimSession."""

    def __init__(self, session: SimSession, handle: str, generation: int, port_desc: dict[str, Any]) -> None:
        self._session = session
        self._handle = handle
        self._generation = generation
        self._port_desc = copy.deepcopy(port_desc)

    @property
    def nbytes(self) -> int:
        return int(self._port_desc["mem_size"])

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(int(d) for d in self._port_desc["shape"])

    @property
    def dtype(self) -> np.dtype:
        return _port_dtype(self._port_desc)

    @property
    def strides(self) -> tuple[int, ...]:
        return tuple(int(s) for s in self._port_desc["strides"])

    @property
    def alive(self) -> bool:
        return self._session._is_buffer_live(self._handle, self._generation)

    def to_numpy(self) -> np.ndarray:
        raw = self._session._read_buffer(self._handle, self.nbytes, self._generation)
        return unpack_port(raw, self._port_desc)

    def release(self) -> None:
        self._session._free_buffer(self._handle, self._generation)

    def __repr__(self) -> str:
        return f"DeviceBuffer({self._handle!r}, shape={self.shape}, dtype={self.dtype}, alive={self.alive})"


@dataclass(frozen=True)
class SimOptions:
    """Execution and diagnostic options for direct ISIM kernel simulation."""

    check_sync: bool = True
    check_lane: bool = True
    profiling: bool = False
    thread_config: str = "0x2000"
    timeout_ms: int = 60000
    show_launch: bool = False
    trace_log: Path | None = None
    trace_dir: Path | None = None
    extra_env: Mapping[str, str] | None = None
    debug: bool = False
    in_process: bool = False
    rv0_only: bool = False
    check_sm_hazard: int | str = 0
    sm_poison: int | None = None
    protect_readonly_gm: bool = False
    isim_lib: Path | None = None
    perf_profile: Path | None = None
    collect_trace: bool = False

    def __post_init__(self) -> None:
        if type(self.timeout_ms) is not int or self.timeout_ms <= 0:
            raise ValueError("timeout_ms must be a positive integer")
        if self.check_sm_hazard == "auto":
            pass
        elif type(self.check_sm_hazard) is not int or self.check_sm_hazard not in (0, 1, 2):
            raise ValueError("check_sm_hazard must be 0, 1, 2, or 'auto'")
        if self.sm_poison is not None and (type(self.sm_poison) is not int or not 0 <= self.sm_poison <= 255):
            raise ValueError("sm_poison must be None or an integer in [0, 255]")
        if type(self.protect_readonly_gm) is not bool:
            raise ValueError("protect_readonly_gm must be a bool")
        if not isinstance(self.thread_config, str) or int(self.thread_config, 0) < 0:
            raise ValueError("thread_config must be a nonnegative integer string")


@dataclass(frozen=True)
class SimResult:
    """Outputs, timing, and diagnostics returned by a direct ISIM kernel run."""

    outputs: tuple[np.ndarray, ...]
    returncode: int
    elapsed_ms: float
    link_ms: float
    latency_cycles: int
    stdout: str
    stderr: str
    debug_elf: Path
    kernel_rv_base: int = 0
    debug_symbols_path: Path | None = None
    trace_dir: Path | None = None

    isim_lib: Path | None = None
    isim_version: str = "unknown"
    capabilities: tuple[str, ...] = ()
    effective_options: Mapping[str, str] = field(default_factory=dict)
    compile_ms: float = 0.0
    wall_ms: float = 0.0
    execution_mode: str = "isolated"
    worker_pid: int | None = None
    startup_ms: float = 0.0
    failure_stage: str | None = None
    input_readbacks: dict[int, np.ndarray] = field(default_factory=dict)
    pipe_stats: tuple[PipeStat, ...] = ()
    diagnostics: tuple[SimDiagnostic, ...] = ()
    device_outputs: tuple[DeviceBuffer, ...] = ()
    trace_events: tuple[SimTraceEvent, ...] = ()
    ncore: int = 2

    def to_macro_trace(
        self,
        *,
        freq_hz: float = 1_300_000_000.0,
        top_bubbles: int = 10,
    ) -> dict[str, Any]:
        """Convert simulated trace events to hw_profile.py's unified MacroTrace dict schema."""
        from .hw_profile import sim_trace_to_macro_trace

        return sim_trace_to_macro_trace(
            self.trace_events,
            ncore=self.ncore,
            freq_hz=freq_hz,
            top_bubbles=top_bubbles,
            latency_cycles=self.latency_cycles,
        )

    @property
    def host_ms(self) -> float:
        """Remaining wall time including cache checks, buffer copies and teardown."""
        return max(0.0, self.wall_ms - self.compile_ms - self.link_ms - self.startup_ms - self.elapsed_ms)

    def format_report(self, *, max_trace_events: int = 20) -> str:
        """Render a human-readable report with DWARF annotations and optional macro trace summary."""
        report, _ = self._diagnostics(max_trace_events)
        return report

    def _diagnostics(self, max_trace_events: int = 20) -> tuple[str, MacroTraceReport | None]:
        """Read the trace once for both the text report and the trial's aggregate counters."""
        from .debug import annotate_diagnostics, build_debug_symbols, parse_macro_trace

        status = "OK" if self.returncode == 0 else f"FAILED (rc={self.returncode}, stage={self.failure_stage})"
        lines = [
            f"ISIM Kernel Run: {status}",
            f"  ISIM={self.isim_lib} version={self.isim_version} mode={self.execution_mode} pid={self.worker_pid}",
            f"  capabilities={','.join(self.capabilities) or 'none reported'}",
            f"  compile={self.compile_ms:.1f}ms link={self.link_ms:.1f}ms startup={self.startup_ms:.1f}ms "
            f"run={self.elapsed_ms:.1f}ms host={self.host_ms:.1f}ms "
            f"wall={self.wall_ms:.1f}ms latency_cycles={self.latency_cycles}",
            f"  kernel_rv_base=0x{self.kernel_rv_base:x} debug_elf={self.debug_elf}",
        ]
        if self.effective_options:
            lines.append("  " + " ".join(f"{k}={v}" for k, v in self.effective_options.items()))
        if self.pipe_stats:
            summary = ", ".join(
                f"{p.name}={p.max_tile_cycles}cyc({p.cmd_count}ops/{p.active_tiles}t)" for p in self.pipe_stats
            )
            lines.append(f"  pipes={summary}")
        if self.diagnostics:
            counts = Counter(ev.kind for ev in self.diagnostics)
            summary = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
            lines.append(f"  diagnostics={len(self.diagnostics)} ({summary})")
        combined = "\n".join(part for part in (self.stdout.strip(), self.stderr.strip()) if part)
        symbols: dict[str, Any] | None = None
        if "pc=0x" in combined or self.trace_dir is not None:
            try:
                if self.debug_symbols_path is not None and self.debug_symbols_path.is_file():
                    symbols = json.loads(self.debug_symbols_path.read_bytes())
                    if not isinstance(symbols, dict) or not isinstance(symbols.get("pc_map"), dict):
                        raise ValueError("invalid debug symbol index")
                elif self.debug_elf.is_file():
                    symbols = build_debug_symbols(self.debug_elf)
            except (OSError, ValueError, ImportError, RuntimeError, subprocess.SubprocessError) as exc:
                symbols = None
                lines.append(f"  Symbols unavailable ({exc})")
        if combined:
            annotated = annotate_diagnostics(combined, symbols, self.kernel_rv_base)
            lines.append("Diagnostics:")
            lines.append(annotated)

        trace_report = None
        if self.trace_dir is not None and self.trace_dir.is_dir():
            trace_report = parse_macro_trace(
                self.trace_dir,
                symbols=symbols,
                kernel_rv_base=self.kernel_rv_base,
                max_events_per_tile=max(0, max_trace_events),
            )
            lines.append(trace_report.format_summary(max_events_per_tile=max_trace_events))
        return "\n".join(lines), trace_report


def _toolchain_lib_dirs() -> list[Path]:
    dirs: list[Path] = []
    try:
        from . import sdk

        dirs.append(sdk.hdpl_root() / "lib")
    except Exception:
        pass
    try:
        import tiiny_export_toolchain

        tc_lib = tiiny_export_toolchain.lib_dir()
        if tc_lib is not None and tc_lib not in dirs:
            dirs.append(tc_lib)
    except Exception:
        pass
    return dirs


def find_isim_lib(path: str | Path | None = None) -> Path:
    """Resolve an explicit library, SDK home, sibling source build, wheel, toolchain lib, or system installation."""
    with target._ENV_LOCK:
        override = path if path is not None else os.environ.get("ISIM_LIB_PATH", "").strip()
        home = os.environ.get("ISIM_HOME", "").strip()
        isim_path = os.environ.get("ISIM_PATH", "").strip()
        library_path = os.environ.get("LD_LIBRARY_PATH", "")
        dyld_path = os.environ.get("DYLD_LIBRARY_PATH", "")
    if override or path is not None:
        candidate = Path(override).expanduser().resolve()
        if not candidate.is_file():
            raise FileNotFoundError(f"ISIM library not found at explicit path: {candidate}")
        return candidate
    lib_names = (
        ("libxh2sim.dylib", "libriscv.dylib", "libxh2sim.so", "libriscv.so")
        if sys.platform == "darwin"
        else ("libxh2sim.so", "libriscv.so", "libxh2sim.dylib")
    )
    if home:
        home_lib = Path(home).expanduser() / "lib"
        for name in lib_names:
            candidate = home_lib / name
            if candidate.is_file():
                return candidate.resolve()
        return find_isim_lib(home_lib / "libriscv.so")
    candidates = []
    project = Path(__file__).resolve().parents[2]
    if project.name == "tiiny-kernels":
        workspace = project.parent.parent
        candidates.extend(
            (
                workspace / "xh2-sim" / "build" / "release",
                workspace / "xh2-sim" / "build" / "debug",
                workspace / "isim" / "output" / "lib",
            )
        )
    for directory in candidates:
        for name in lib_names:
            candidate = directory / name
            if candidate.is_file():
                return candidate.resolve()
    try:
        import xh2_sim

        return Path(xh2_sim.lib_path()).resolve()
    except (ImportError, FileNotFoundError, OSError):
        pass
    fallback = []
    if isim_path:
        fallback.append(Path(isim_path).expanduser() / "lib")
    fallback.extend(_toolchain_lib_dirs())
    fallback.extend(Path(entry) for entry in library_path.split(os.pathsep) if entry)
    fallback.extend(Path(entry) for entry in dyld_path.split(os.pathsep) if entry)
    fallback.extend((Path("/usr/local/lib"), Path("/usr/lib")))
    for directory in fallback:
        for name in lib_names:
            candidate = directory / name
            if candidate.is_file():
                return candidate.resolve()
    for soname in ("xh2sim", "riscv"):
        found = ctypes.util.find_library(soname)
        if found and Path(found).is_file():
            return Path(found).resolve()
    raise FileNotFoundError(
        "Could not locate libxh2sim.so/libxh2sim.dylib or libriscv.so. Set isim_lib, ISIM_LIB_PATH or ISIM_HOME"
    )


_REPORTED_SETTINGS = {
    "RUN_ON_SUBTARGET",
    "ISIM_ASYNC",
    "ISIM_THREAD_CONFIG",
    "ISIM_PROFILING",
    "ISIM_CHECK_DONE",
    "ISIM_CHECK_LANE",
    "ISIM_XH2_RV0_ONLY",
    "ISIM_CHECK_SM_HAZARD",
    "ISIM_SM_POISON",
    "ISIM_PROTECT_RO_GM",
    "ISIM_TIMEOUT",
    "ISIM_SHOW_LAUNCH",
    "ISIM_DUMP_AICORE",
}


def _settings(options: SimOptions) -> dict[str, str]:
    with target._ENV_LOCK:
        extra = dict(options.extra_env or {})
        if any(not isinstance(key, str) for key in extra):
            raise TypeError("extra_env keys must be strings")
        env = {"RUN_ON_SUBTARGET": target.resolve_subtarget(extra)}
        async_mode = os.environ.get("ISIM_ASYNC", "0")
    env["ISIM_THREAD_CONFIG"] = str(options.thread_config)
    env["ISIM_PROFILING"] = "1" if (options.profiling or options.collect_trace) else "0"
    if options.perf_profile is not None:
        env["XH2_PERF_PROFILE"] = str(Path(options.perf_profile).expanduser().resolve())
    env["ISIM_CHECK_DONE"] = "1" if options.check_sync else "0"
    env["ERROR_REPEAT_DONE"] = "1" if options.check_sync else "0"
    env["SHOW_DONE_LEFT"] = "1" if options.check_sync else "0"
    env["ISIM_CHECK_LANE"] = "1" if options.check_lane else "0"
    env["ISIM_XH2_RV0_ONLY"] = "1" if options.rv0_only else "0"
    env["ISIM_CHECK_SM_HAZARD"] = "auto" if options.check_sm_hazard == "auto" else str(int(options.check_sm_hazard))
    if options.sm_poison is not None:
        env["ISIM_SM_POISON"] = str(int(options.sm_poison))
    if options.protect_readonly_gm:
        env["ISIM_PROTECT_RO_GM"] = "1"
    env["ISIM_TIMEOUT"] = str(int(options.timeout_ms))
    env["ISIM_SHOW_LAUNCH"] = "1" if options.show_launch else "0"
    env["ISIM_RUN_NOTES"] = "0"
    if options.trace_log is not None:
        env["LOG_HM_SIM_OUT"] = str(Path(options.trace_log).expanduser().resolve())
    if options.trace_dir is not None:
        trace_path = Path(options.trace_dir).expanduser().resolve()
        trace_path.mkdir(parents=True, exist_ok=True)
        # The direct runner always opens device 0. Claim its directory before the
        # simulator harts race to create it or another launch starts writing.
        try:
            if any(trace_path.glob("device*/core_instr*.txt")):
                raise FileExistsError
            (trace_path / "device0").mkdir()
        except FileExistsError:
            trace_path = Path(tempfile.mkdtemp(prefix="run_", dir=trace_path))
            (trace_path / "device0").mkdir()
        env["ISIM_DUMP_AICORE"] = str(trace_path)
        env["DEBUG_CORE"] = "0xb2"
    for key, value in extra.items():
        if key == "RUN_ON_SUBTARGET":
            continue  # Already validated and normalized for the worker's environment key.
        if key in env and str(value) != env[key]:
            raise ValueError(f"extra_env conflicts with SimOptions for {key}")
        env[key] = str(value)
    env.setdefault("ISIM_ASYNC", async_mode)
    if env["ISIM_ASYNC"] not in ("0", "1"):
        raise ValueError("ISIM_ASYNC must be 0 or 1")
    return env


def simulate_bundle(
    bundle_dir: str | Path,
    inputs: Sequence[np.ndarray | DeviceBuffer],
    *,
    weights: Mapping[str, np.ndarray] | None = None,
    work_dir: str | Path | None = None,
    options: SimOptions | None = None,
    session: SimSession | None = None,
    readback_inputs: Sequence[int] | None = None,
    keep_outputs: bool = False,
) -> SimResult:
    """Simulate a compiled bundle. Read back its declared writable inputs unless overridden."""
    start = time.perf_counter()
    opts = options or SimOptions()
    if session is not None and opts.in_process:
        raise ValueError("SimSession requires process isolation. Set in_process=False")
    if work_dir is None:
        cache_home = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        work_dir = cache_home / "tiiny-kernels" / "isim"
    linked = link_bundle(bundle_dir, work_dir, debug=opts.debug, rv0_only=opts.rv0_only)
    result = run_linked(
        linked,
        inputs,
        weights=weights,
        options=opts,
        session=session,
        readback_inputs=readback_inputs,
        keep_outputs=keep_outputs,
    )
    return replace(result, link_ms=linked.link_ms, wall_ms=(time.perf_counter() - start) * 1000)


def run_linked(
    linked: LinkedKernel,
    inputs: Sequence[np.ndarray | DeviceBuffer],
    *,
    weights: Mapping[str, np.ndarray] | None,
    options: SimOptions,
    session: SimSession | None = None,
    readback_inputs: Sequence[int] | None = None,
    keep_outputs: bool = False,
) -> SimResult:
    """Execute a verified link in the same evaluation, preserving worker diagnostics."""
    start = time.perf_counter()
    if type(keep_outputs) is not bool:
        raise ValueError("keep_outputs must be a bool")
    opts = options
    if session is not None and opts.in_process:
        raise ValueError("SimSession requires process isolation. Set in_process=False")
    if keep_outputs:
        if session is None:
            raise ValueError("keep_outputs=True requires a SimSession")
        if opts.trace_dir is not None or opts.trace_log is not None:
            raise ValueError("keep_outputs=True cannot be combined with trace_dir or trace_log")
    indices = linked.bundle.spec.writable_inputs if readback_inputs is None else tuple(readback_inputs)
    data_ports = len(linked.bundle.spec.inputs)
    if any(type(i) is not int or not 0 <= i < data_ports for i in indices) or len(set(indices)) != len(indices):
        raise ValueError("readback_inputs must contain distinct data input indices")
    unwrapped: list[Any] = []
    for item in inputs:
        if isinstance(item, DeviceBuffer):
            if session is None or item._session is not session:
                raise ValueError("DeviceBuffer inputs must be passed with their owning SimSession")
            if not item.alive:
                raise RuntimeError("DeviceBuffer is no longer valid (released, session restarted, or closed)")
            unwrapped.append(DeviceBufferRef(item._handle, item._port_desc))
        else:
            unwrapped.append(item)
    lib = find_isim_lib(opts.isim_lib)
    settings = _settings(opts)
    payloads, outputs, lut, weight_indices = prepare_launch_buffers(linked.bundle, unwrapped, weights)
    sizes = [port["mem_size"] for port in outputs]
    args = (lib, settings, linked.bin_path, payloads, sizes, lut, linked.ncore)
    if opts.in_process:
        run = isim_worker.in_process(*args, readback_inputs=indices)
        mode = "in_process"
    else:
        writable = set(linked.bundle.spec.writable_inputs) | set(indices)
        ro_indices = tuple(i for i in range(data_ports) if i not in writable) + tuple(weight_indices)
        run = isim_worker.isolated(
            *args,
            session=session,
            readback_inputs=indices,
            weight_indices=weight_indices,
            kernel_key=f"{linked.bundle.digest}:{linked.bin_path.parent.name}",
            protect_ro_indices=ro_indices,
            keep_outputs=keep_outputs,
            perf_profile=settings.get("XH2_PERF_PROFILE"),
            collect_trace=bool(opts.collect_trace),
        )
        mode = "session" if session is not None else "isolated"
    outputs_host: tuple[np.ndarray, ...] = ()
    device_outputs: tuple[DeviceBuffer, ...] = ()
    readbacks: dict[int, np.ndarray] = {}
    if run.returncode == 0:
        # Readbacks follow the declared outputs only on the host transport.
        # Device slot order and scratch/weight allocation stay unchanged.
        ports = linked.bundle.model_doc["Model"]["inputs"]
        if keep_outputs:
            assert session is not None
            device_outputs = tuple(
                DeviceBuffer(session, h, session._generation, desc)
                for h, desc in zip(run.output_handles, outputs, strict=True)
            )
            readback_descs = [ports[i] for i in indices]
            readback_arrays = tuple(
                unpack_port(raw, desc) for raw, desc in zip(run.outputs, readback_descs, strict=True)
            )
            readbacks = dict(zip(indices, readback_arrays, strict=True))
        else:
            descriptors = [*outputs, *(ports[i] for i in indices)]
            arrays = tuple(unpack_port(raw, desc) for raw, desc in zip(run.outputs, descriptors, strict=True))
            outputs_host = arrays[: len(outputs)]
            readbacks = dict(zip(indices, arrays[len(outputs) :], strict=True))
    return SimResult(
        outputs=outputs_host,
        device_outputs=device_outputs,
        input_readbacks=readbacks,
        returncode=run.returncode,
        elapsed_ms=run.elapsed_ms,
        link_ms=0.0,
        latency_cycles=run.latency_cycles,
        stdout=run.stdout,
        stderr=run.stderr,
        debug_elf=linked.debug_elf_path,
        kernel_rv_base=run.kernel_rv_base,
        debug_symbols_path=linked.debug_symbols_path,
        trace_dir=Path(settings["ISIM_DUMP_AICORE"]) if opts.trace_dir else None,
        isim_lib=lib,
        isim_version=run.version,
        capabilities=run.capabilities,
        effective_options={key: value for key, value in settings.items() if key in _REPORTED_SETTINGS},
        wall_ms=(time.perf_counter() - start) * 1000,
        execution_mode=mode,
        worker_pid=run.pid,
        startup_ms=run.startup_ms,
        failure_stage=run.failure_stage,
        pipe_stats=tuple(PipeStat(**item) for item in run.pipe_stats),
        diagnostics=tuple(SimDiagnostic(**item) for item in run.diagnostics),
        trace_events=tuple(SimTraceEvent(**item) for item in run.trace_events),
        ncore=int(linked.ncore),
    )


def simulate(
    kernel_or_op: Kernel | KernelOp,
    inputs: Sequence[np.ndarray | DeviceBuffer],
    *,
    cache: str | Path,
    weights: Mapping[str, np.ndarray] | None = None,
    work_dir: str | Path | None = None,
    options: SimOptions | None = None,
    session: SimSession | None = None,
    readback_inputs: Sequence[int] | None = None,
    keep_outputs: bool = False,
) -> SimResult:
    """Compile and simulate a kernel, optionally reading mutated input buffers by data port index.

    By default, read back the declared writable inputs. Pass an explicit sequence to replace
    that selection, or ``()`` to skip readback. The caller's arrays are unchanged.
    On success, ``input_readbacks`` holds snapshots indexed
    by the requested ports. Packed G32E8 arrays contain the original INT8 bit patterns.
    """

    kernel = as_kernel(kernel_or_op)
    opts = options or SimOptions()
    start = time.perf_counter()
    cache = Path(cache).expanduser().resolve()
    bundle = kernel.compile(cache, debug=opts.debug)
    compile_ms = (time.perf_counter() - start) * 1000
    result = simulate_bundle(
        bundle,
        inputs,
        weights=weights,
        work_dir=work_dir or cache / "isim",
        options=opts,
        session=session,
        readback_inputs=readback_inputs,
        keep_outputs=keep_outputs,
    )
    return replace(result, compile_ms=compile_ms, wall_ms=(time.perf_counter() - start) * 1000)


__all__ = [
    "DeviceBuffer",
    "LinkedKernel",
    "PipeStat",
    "SimDiagnostic",
    "SimOptions",
    "SimResult",
    "SimSession",
    "SimTraceEvent",
    "find_isim_lib",
    "link_bundle",
    "run_linked",
    "simulate",
    "simulate_bundle",
]
