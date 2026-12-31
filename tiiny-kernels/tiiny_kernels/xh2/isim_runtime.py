"""Minimal XH2 HAL bindings. Keep native execution in a disposable process by default."""

from __future__ import annotations

import ctypes
import os
import struct
import time
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path
from typing import Any


_GM_BASE_AS_RV = 0x1000000000
_CORE_VERSION_XH2 = 2
_MEM_TYPE_GLBM = 0
_ALIGN_BYTES = 64
_ZERO_CHUNK = bytes(1 << 20)
_DEFAULT_MAX_PINNED_BYTES = 2 << 30

_BufferLike = bytes | bytearray | memoryview
_VarSpec = tuple[str, Any] | tuple[str, str, _BufferLike | None, int]


class _DeviceInfo(ctypes.Structure):
    _fields_ = [
        ("glb_mem_base", ctypes.c_uint64),
        ("glb_mem_size", ctypes.c_uint64),
        ("spm0_mem_base", ctypes.c_uint64),
        ("spm1_mem_base", ctypes.c_uint64),
        ("spm_mem_size", ctypes.c_uint64),
    ]


class _LaunchInfo(ctypes.Structure):
    _fields_ = [
        ("stream_id", ctypes.c_uint64),
        ("kernel_addr", ctypes.c_uint64),
        ("kernel_size", ctypes.c_uint32),
        ("param_addr0", ctypes.c_uint64),
        ("param_addr1", ctypes.c_uint64),
        ("param_size", ctypes.c_uint32),
        ("ilm_mode", ctypes.c_uint32),
        ("core_num", ctypes.c_uint32),
        ("tile_num", ctypes.c_uint32),
    ]


assert ctypes.sizeof(_LaunchInfo) == 56, f"Unexpected LaunchInfo size: {ctypes.sizeof(_LaunchInfo)}"


class _StreamInfo(ctypes.Structure):
    _fields_ = [("stream_id", ctypes.c_uint64), ("tgid", ctypes.c_uint64), ("timeout", ctypes.c_uint64)]


_XH2_SIM_MAX_PROCS = 32
_XH2_SIM_MAX_PIPES = 32
_XH2_SIM_MAX_DIAG_EVENTS = 64


class _Xh2SimConfig(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("thread_config", ctypes.c_int32),
        ("profiling", ctypes.c_int32),
        ("check_done", ctypes.c_int32),
        ("error_repeat_done", ctypes.c_int32),
        ("show_done_left", ctypes.c_int32),
        ("check_lane", ctypes.c_int32),
        ("rv0_only", ctypes.c_int32),
        ("check_sm_hazard", ctypes.c_int32),
        ("show_launch", ctypes.c_int32),
        ("timeout_ms", ctypes.c_int64),
        ("sm_poison", ctypes.c_int32),
        ("reserved", ctypes.c_int32),
    ]


class _Xh2SimRunResult(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("returncode", ctypes.c_int32),
        ("latency_cycles", ctypes.c_uint64),
        ("core_end_cyc", ctypes.c_uint64),
        ("sm_hazard_count", ctypes.c_uint64),
        ("proc_count", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("proc_end_cyc", ctypes.c_uint64 * _XH2_SIM_MAX_PROCS),
    ]


class _Xh2SimPipeStat(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char * 32),
        ("total_cycles", ctypes.c_uint64),
        ("max_tile_cycles", ctypes.c_uint64),
        ("min_tile_cycles", ctypes.c_uint64),
        ("cmd_count", ctypes.c_uint64),
        ("active_tiles", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


class _Xh2SimDiagEvent(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_uint32),
        ("severity", ctypes.c_uint32),
        ("device_id", ctypes.c_int32),
        ("tile_id", ctypes.c_int32),
        ("proc_id", ctypes.c_int32),
        ("reserved", ctypes.c_uint32),
        ("pc", ctypes.c_uint64),
        ("addr_begin", ctypes.c_uint64),
        ("addr_end", ctypes.c_uint64),
        ("detail", ctypes.c_char * 160),
    ]


class _Xh2SimTraceEvent(ctypes.Structure):
    _fields_ = [
        ("tile_id", ctypes.c_uint16),
        ("proc_id", ctypes.c_uint16),
        ("engine_id", ctypes.c_uint16),
        ("flags", ctypes.c_uint16),
        ("issue_cycle", ctypes.c_uint64),
        ("start_cycle", ctypes.c_uint64),
        ("end_cycle", ctypes.c_uint64),
        ("work_units", ctypes.c_uint32),
        ("subname", ctypes.c_char * 28),
    ]


assert ctypes.sizeof(_Xh2SimConfig) == 56, f"Unexpected _Xh2SimConfig size: {ctypes.sizeof(_Xh2SimConfig)}"
assert ctypes.sizeof(_Xh2SimRunResult) == 296, f"Unexpected _Xh2SimRunResult size: {ctypes.sizeof(_Xh2SimRunResult)}"
assert ctypes.sizeof(_Xh2SimPipeStat) == 72, f"Unexpected _Xh2SimPipeStat size: {ctypes.sizeof(_Xh2SimPipeStat)}"
assert ctypes.sizeof(_Xh2SimDiagEvent) == 208, f"Unexpected _Xh2SimDiagEvent size: {ctypes.sizeof(_Xh2SimDiagEvent)}"
assert ctypes.sizeof(_Xh2SimTraceEvent) == 64, f"Unexpected _Xh2SimTraceEvent size: {ctypes.sizeof(_Xh2SimTraceEvent)}"

_TRACE_EVENT_STRUCT = struct.Struct("<HHHHQQQI28s")


_DIAG_KINDS = {
    1: "sm_hazard",
    2: "gm_ro_write",
    3: "hang_snapshot",
    4: "lane_conflict",
    5: "unconsumed_sync",
}
_DIAG_SEVERITIES = {1: "warn", 2: "error"}


# include/xh2_sim/sim_hm_ipu.h
_CAPABILITIES = {
    1: "rv0_only",
    2: "check_sm_hazard",
    4: "hang_snapshot",
    8: "dynamic_config",
    16: "pipe_stats",
    32: "sm_poison",
    64: "ro_gm_guard",
    128: "diag_events",
    256: "perf_trace",
}


def library_info(lib: ctypes.CDLL) -> tuple[str, tuple[str, ...]]:
    """Old runtimes support ordinary launches without opt-in XH2 diagnostics."""
    version = "unknown"
    flags = 0
    if hasattr(lib, "sim_get_version"):
        lib.sim_get_version.argtypes = []
        lib.sim_get_version.restype = ctypes.c_char_p
        version = (lib.sim_get_version() or b"unknown").decode(errors="replace").strip()
    if hasattr(lib, "sim_hm_ipu_xh2_capabilities"):
        lib.sim_hm_ipu_xh2_capabilities.argtypes = []
        lib.sim_hm_ipu_xh2_capabilities.restype = ctypes.c_uint64
        flags = lib.sim_hm_ipu_xh2_capabilities()
    return version, tuple(name for bit, name in _CAPABILITIES.items() if bit & flags)


def open_runtime(path: Path) -> tuple[ctypes.CDLL, str, tuple[str, ...]]:
    lib = _load_isim_lib(path)
    version, features = library_info(lib)
    if os.environ.get("ISIM_CHECK_SM_HAZARD") == "auto":
        os.environ["ISIM_CHECK_SM_HAZARD"] = "2" if "check_sm_hazard" in features else "0"
    for name, key in (("rv0_only", "ISIM_XH2_RV0_ONLY"), ("check_sm_hazard", "ISIM_CHECK_SM_HAZARD")):
        if os.environ.get(key, "0") != "0" and name not in features:
            raise RuntimeError(f"{path} lacks {name} support. Set ISIM_LIB_PATH to a compatible ISIM build")
    poison_env = os.environ.get("ISIM_SM_POISON", "-1")
    if int(poison_env, 0) >= 0 and "sm_poison" not in features:
        raise RuntimeError(f"{path} lacks sm_poison support. Set ISIM_LIB_PATH to a compatible xh2-sim build")
    if os.environ.get("ISIM_PROTECT_RO_GM", "0") != "0" and "ro_gm_guard" not in features:
        raise RuntimeError(f"{path} lacks ro_gm_guard support. Set ISIM_LIB_PATH to a compatible xh2-sim build")
    return lib, version, features


def _load_isim_lib(lib_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(lib_path))
    lib.sim_set_core_version.argtypes = [ctypes.c_int, ctypes.c_bool]
    lib.sim_set_core_version.restype = ctypes.c_bool

    lib.sim_hm_ipu_create.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
    lib.sim_hm_ipu_create.restype = ctypes.c_int32

    lib.sim_hm_ipu_destroy.argtypes = [ctypes.c_void_p]
    lib.sim_hm_ipu_destroy.restype = ctypes.c_int32

    lib.sim_hm_ipu_init.argtypes = [ctypes.c_void_p]
    lib.sim_hm_ipu_init.restype = ctypes.c_int32

    lib.sim_hm_ipu_device_params.argtypes = [ctypes.c_void_p, ctypes.POINTER(_DeviceInfo)]
    lib.sim_hm_ipu_device_params.restype = ctypes.c_int32

    lib.sim_hm_ipu_mem_alloc.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int,
    ]
    lib.sim_hm_ipu_mem_alloc.restype = ctypes.c_int32

    lib.sim_hm_ipu_mem_free.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.sim_hm_ipu_mem_free.restype = ctypes.c_int32

    lib.sim_hm_ipu_mem_write.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64]
    lib.sim_hm_ipu_mem_write.restype = ctypes.c_int32

    lib.sim_hm_ipu_mem_read.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64]
    lib.sim_hm_ipu_mem_read.restype = ctypes.c_int32

    lib.sim_hm_ipu_submit.argtypes = [ctypes.c_void_p, ctypes.POINTER(_LaunchInfo)]
    lib.sim_hm_ipu_submit.restype = ctypes.c_int32

    lib.sim_hm_ipu_join.argtypes = [ctypes.c_void_p, ctypes.POINTER(_StreamInfo)]
    lib.sim_hm_ipu_join.restype = ctypes.c_int32

    if hasattr(lib, "sim_get_last_kernel_latency"):
        lib.sim_get_last_kernel_latency.argtypes = []
        lib.sim_get_last_kernel_latency.restype = ctypes.c_uint64
    if hasattr(lib, "sim_get_core_end_cyc"):
        lib.sim_get_core_end_cyc.argtypes = []
        lib.sim_get_core_end_cyc.restype = ctypes.c_uint64
    if hasattr(lib, "xh2_sim_abi_version"):
        lib.xh2_sim_abi_version.argtypes = []
        lib.xh2_sim_abi_version.restype = ctypes.c_uint32
    if hasattr(lib, "xh2_sim_apply_config"):
        lib.xh2_sim_apply_config.argtypes = [ctypes.POINTER(_Xh2SimConfig)]
        lib.xh2_sim_apply_config.restype = ctypes.c_int32
    if hasattr(lib, "xh2_sim_run_launch"):
        lib.xh2_sim_run_launch.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_LaunchInfo),
            ctypes.POINTER(_Xh2SimConfig),
            ctypes.POINTER(_Xh2SimRunResult),
        ]
        lib.xh2_sim_run_launch.restype = ctypes.c_int32
    if hasattr(lib, "xh2_sim_get_pipe_stats"):
        lib.xh2_sim_get_pipe_stats.argtypes = [ctypes.POINTER(_Xh2SimPipeStat), ctypes.c_uint32]
        lib.xh2_sim_get_pipe_stats.restype = ctypes.c_uint32
    if hasattr(lib, "xh2_sim_get_trace_event_count"):
        lib.xh2_sim_get_trace_event_count.argtypes = []
        lib.xh2_sim_get_trace_event_count.restype = ctypes.c_uint32
    if hasattr(lib, "xh2_sim_get_trace_events"):
        lib.xh2_sim_get_trace_events.argtypes = [ctypes.POINTER(_Xh2SimTraceEvent), ctypes.c_uint32]
        lib.xh2_sim_get_trace_events.restype = ctypes.c_uint32
    if hasattr(lib, "xh2_sim_engine_name"):
        lib.xh2_sim_engine_name.argtypes = [ctypes.c_uint16]
        lib.xh2_sim_engine_name.restype = ctypes.c_char_p
    if hasattr(lib, "xh2_sim_load_perf_profile"):
        lib.xh2_sim_load_perf_profile.argtypes = [ctypes.c_char_p]
        lib.xh2_sim_load_perf_profile.restype = ctypes.c_int32
    if hasattr(lib, "xh2_sim_clear_ro_ranges"):
        lib.xh2_sim_clear_ro_ranges.argtypes = [ctypes.c_void_p]
        lib.xh2_sim_clear_ro_ranges.restype = None
    if hasattr(lib, "xh2_sim_add_ro_range"):
        lib.xh2_sim_add_ro_range.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_char_p]
        lib.xh2_sim_add_ro_range.restype = ctypes.c_int32
    if hasattr(lib, "xh2_sim_clear_diagnostics"):
        lib.xh2_sim_clear_diagnostics.argtypes = []
        lib.xh2_sim_clear_diagnostics.restype = None
    if hasattr(lib, "xh2_sim_get_diagnostics"):
        lib.xh2_sim_get_diagnostics.argtypes = [ctypes.POINTER(_Xh2SimDiagEvent), ctypes.c_uint32]
        lib.xh2_sim_get_diagnostics.restype = ctypes.c_uint32
    return lib


def collect_diag_events(lib: ctypes.CDLL) -> tuple[dict[str, object], ...]:
    if not hasattr(lib, "xh2_sim_get_diagnostics"):
        return ()
    buf = (_Xh2SimDiagEvent * _XH2_SIM_MAX_DIAG_EVENTS)()
    count = int(lib.xh2_sim_get_diagnostics(buf, _XH2_SIM_MAX_DIAG_EVENTS))
    events = []
    for i in range(min(count, _XH2_SIM_MAX_DIAG_EVENTS)):
        ev = buf[i]
        events.append(
            {
                "kind": _DIAG_KINDS.get(int(ev.kind), f"unknown({int(ev.kind)})"),
                "severity": _DIAG_SEVERITIES.get(int(ev.severity), "error"),
                "device_id": int(ev.device_id),
                "tile_id": int(ev.tile_id),
                "proc_id": int(ev.proc_id),
                "pc": int(ev.pc),
                "addr_begin": int(ev.addr_begin),
                "addr_end": int(ev.addr_end),
                "detail": ev.detail.decode(errors="replace"),
            }
        )
    return tuple(events)


def collect_pipe_stats(lib: ctypes.CDLL) -> tuple[dict[str, object], ...]:
    if not hasattr(lib, "xh2_sim_get_pipe_stats"):
        return ()
    buf = (_Xh2SimPipeStat * _XH2_SIM_MAX_PIPES)()
    count = int(lib.xh2_sim_get_pipe_stats(buf, _XH2_SIM_MAX_PIPES))
    stats = []
    for i in range(min(count, _XH2_SIM_MAX_PIPES)):
        item = buf[i]
        stats.append(
            {
                "name": item.name.decode(errors="replace"),
                "total_cycles": int(item.total_cycles),
                "max_tile_cycles": int(item.max_tile_cycles),
                "min_tile_cycles": int(item.min_tile_cycles),
                "cmd_count": int(item.cmd_count),
                "active_tiles": int(item.active_tiles),
            }
        )
    return tuple(stats)


def collect_engine_names(lib: ctypes.CDLL) -> dict[int, str]:
    if not hasattr(lib, "xh2_sim_engine_name"):
        return {}
    names: dict[int, str] = {}
    for eid in range(32):
        raw = lib.xh2_sim_engine_name(eid)
        if not raw:
            continue
        name = raw.decode(errors="replace")
        names[eid] = name
        if name == "other" and eid > 0:
            break
    return names


def collect_trace_events_bytes(lib: ctypes.CDLL) -> bytes:
    if not hasattr(lib, "xh2_sim_get_trace_event_count") or not hasattr(lib, "xh2_sim_get_trace_events"):
        return b""
    count = int(lib.xh2_sim_get_trace_event_count())
    if count <= 0:
        return b""
    buf = (_Xh2SimTraceEvent * count)()
    got = int(lib.xh2_sim_get_trace_events(buf, count))
    if got <= 0:
        return b""
    return ctypes.string_at(buf, got * ctypes.sizeof(_Xh2SimTraceEvent))


def decode_trace_events(raw: bytes, engine_names: dict[int, str]) -> tuple[dict[str, object], ...]:
    if not raw:
        return ()
    usable = (len(raw) // _TRACE_EVENT_STRUCT.size) * _TRACE_EVENT_STRUCT.size
    if usable == 0:
        return ()
    events: list[dict[str, object]] = []
    for (
        tile_id,
        proc_id,
        engine_id,
        flags,
        issue_cyc,
        start_cyc,
        end_cyc,
        work_units,
        sub_raw,
    ) in _TRACE_EVENT_STRUCT.iter_unpack(memoryview(raw)[:usable]):
        sub = sub_raw.split(b"\x00", 1)[0].decode(errors="replace")
        events.append(
            {
                "tile_id": int(tile_id),
                "proc_id": int(proc_id),
                "engine": engine_names.get(int(engine_id), f"engine_{engine_id}"),
                "flags": int(flags),
                "issue_cycle": int(issue_cyc),
                "start_cycle": int(start_cyc),
                "end_cycle": int(end_cyc),
                "work_units": int(work_units),
                "subname": sub,
            }
        )
    return tuple(events)


@contextmanager
def _read_ptr(data: _BufferLike):
    """Yield a read-only void* to ``data`` without copying contiguous bytes or writable buffers."""
    if isinstance(data, bytes):
        buf = ctypes.c_char_p(data)
        try:
            yield ctypes.cast(buf, ctypes.c_void_p)
        finally:
            del buf
        return
    if isinstance(data, memoryview):
        mv = data
        owns_mv = False
    else:
        mv = memoryview(data)
        owns_mv = True
    raw = mv if mv.format == "B" else mv.cast("B")
    owns_raw = raw is not mv
    c_buf = None
    arr = None
    owned = None
    buf = None
    try:
        if mv.c_contiguous and not mv.readonly:
            c_buf = (ctypes.c_char * raw.nbytes).from_buffer(raw)
            yield ctypes.c_void_p(ctypes.addressof(c_buf))
        elif mv.c_contiguous:
            import numpy as np

            arr = np.frombuffer(mv, dtype=np.uint8)
            yield ctypes.c_void_p(int(arr.ctypes.data))
        else:
            owned = mv.tobytes()
            buf = ctypes.c_char_p(owned)
            yield ctypes.cast(buf, ctypes.c_void_p)
    finally:
        del c_buf, arr, buf, owned
        if owns_raw:
            raw.release()
        if owns_mv:
            mv.release()


@contextmanager
def _write_ptr(dst: bytearray | memoryview):
    if isinstance(dst, memoryview):
        mv = dst
        owns_mv = False
    else:
        mv = memoryview(dst)
        owns_mv = True
    raw = mv if mv.format == "B" else mv.cast("B")
    owns_raw = raw is not mv
    c_buf = None
    try:
        c_buf = (ctypes.c_char * raw.nbytes).from_buffer(raw)
        yield ctypes.c_void_p(ctypes.addressof(c_buf))
    finally:
        del c_buf
        if owns_raw:
            raw.release()
        if owns_mv:
            mv.release()


class DeviceRuntime:
    """Persistent XH2 ISIM device handle with LRU-pinned GM buffers for kernels, LUTs and weights."""

    def __init__(self, lib: ctypes.CDLL, *, max_pinned_bytes: int = _DEFAULT_MAX_PINNED_BYTES) -> None:
        self._lib = lib
        self._max_pinned_bytes = max_pinned_bytes
        self._pinned: OrderedDict[tuple[str, str], tuple[int, int, int]] = OrderedDict()
        self._pinned_bytes = 0
        self._closed = False
        self._buffers: dict[str, tuple[int, int, int]] = {}
        self._next_buf_id: int = 1
        self.last_pipe_stats: tuple[dict[str, object], ...] = ()
        self.last_diagnostics: tuple[dict[str, object], ...] = ()
        self.last_output_handles: tuple[str, ...] = ()
        self.last_trace_bytes: bytes = b""
        self.last_engine_names: dict[int, str] = {}
        if not lib.sim_set_core_version(_CORE_VERSION_XH2, True):
            raise RuntimeError("sim_set_core_version(XH2, true) failed")
        handle = ctypes.c_void_p()
        if lib.sim_hm_ipu_create(0, ctypes.byref(handle)) != 0:
            raise RuntimeError("sim_hm_ipu_create(0) failed")
        self._handle = handle
        try:
            if lib.sim_hm_ipu_init(handle) != 0:
                raise RuntimeError("sim_hm_ipu_init failed")
            di = _DeviceInfo()
            if lib.sim_hm_ipu_device_params(handle, ctypes.byref(di)) != 0:
                raise RuntimeError("sim_hm_ipu_device_params failed")
            self._glb_base = int(di.glb_mem_base)
        except Exception:
            lib.sim_hm_ipu_destroy(handle)
            self._closed = True
            raise

    def _gm_to_rv(self, dev_addr: int) -> int:
        return _GM_BASE_AS_RV + (dev_addr - self._glb_base)

    def _alloc_raw(self, nbytes: int) -> tuple[int, int]:
        size = max(1, int(nbytes)) + _ALIGN_BYTES
        raw_addr = ctypes.c_uint64(0)
        if self._lib.sim_hm_ipu_mem_alloc(self._handle, size, ctypes.byref(raw_addr), _MEM_TYPE_GLBM) != 0:
            raise RuntimeError(f"sim_hm_ipu_mem_alloc({size}) failed")
        raw = int(raw_addr.value)
        aligned = (raw + _ALIGN_BYTES - 1) & ~(_ALIGN_BYTES - 1)
        return raw, aligned

    def _write_gm(self, dev_addr: int, data: _BufferLike) -> None:
        size = len(data)
        if size == 0:
            return
        with _read_ptr(data) as ptr:
            if self._lib.sim_hm_ipu_mem_write(self._handle, ptr, dev_addr, size) != 0:
                raise RuntimeError(f"sim_hm_ipu_mem_write(0x{dev_addr:x}, {size}) failed")

    def _write_gm_zero(self, dev_addr: int, nbytes: int) -> None:
        remaining = int(nbytes)
        offset = 0
        chunk_len = len(_ZERO_CHUNK)
        with _read_ptr(_ZERO_CHUNK) as chunk_ptr:
            while remaining > 0:
                step = chunk_len if remaining > chunk_len else remaining
                if self._lib.sim_hm_ipu_mem_write(self._handle, chunk_ptr, dev_addr + offset, step) != 0:
                    raise RuntimeError(f"sim_hm_ipu_mem_write(0x{dev_addr + offset:x}, {step}) failed")
                offset += step
                remaining -= step

    def _read_gm_into(self, dev_addr: int, dst: bytearray | memoryview) -> None:
        size = len(dst)
        if size == 0:
            return
        with _write_ptr(dst) as ptr:
            if self._lib.sim_hm_ipu_mem_read(self._handle, dev_addr, ptr, size) != 0:
                raise RuntimeError(f"sim_hm_ipu_mem_read(0x{dev_addr:x}, {size}) failed")

    def _register_buffer(self, raw: int, aligned: int, size: int) -> str:
        handle = f"buf_{self._next_buf_id}"
        self._next_buf_id += 1
        self._buffers[handle] = (raw, aligned, int(size))
        return handle

    def read_buffer_into(self, handle: str, dst: bytearray | memoryview) -> None:
        entry = self._buffers.get(handle)
        if entry is None:
            raise RuntimeError(f"DeviceBuffer {handle!r} is not live in DeviceRuntime")
        _raw, aligned, size = entry
        if len(dst) != size:
            raise ValueError(f"DeviceBuffer {handle!r} read size {len(dst)} != {size}")
        self._read_gm_into(aligned, dst)

    def free_buffer(self, handle: str) -> bool:
        entry = self._buffers.pop(handle, None)
        if entry is None:
            return False
        self._lib.sim_hm_ipu_mem_free(self._handle, entry[0])
        return True

    def has_pinned(self, kind: str, key: str) -> bool:
        return (kind, key) in self._pinned

    def _evict_for(self, needed: int, protected: set[tuple[str, str]]) -> None:
        if self._pinned_bytes + needed <= self._max_pinned_bytes:
            return
        for entry in list(self._pinned.keys()):
            if self._pinned_bytes + needed <= self._max_pinned_bytes:
                break
            if entry in protected:
                continue
            self._free_pinned(entry)
            if entry[0] == "lut":
                self._free_pinned(("const_table", entry[1]))
            elif entry[0] == "const_table":
                self._free_pinned(("lut", entry[1]))

    def _free_pinned(self, entry: tuple[str, str]) -> None:
        item = self._pinned.pop(entry, None)
        if item is None:
            return
        raw_addr, _aligned, size = item
        self._pinned_bytes -= size
        self._lib.sim_hm_ipu_mem_free(self._handle, raw_addr)

    def _pin(self, kind: str, key: str, data: _BufferLike, protected: set[tuple[str, str]]) -> int:
        entry = (kind, key)
        if entry in self._pinned:
            self._pinned.move_to_end(entry)
            protected.add(entry)
            return self._pinned[entry][1]
        size = len(data)
        self._evict_for(size, protected)
        raw, aligned = self._alloc_raw(size)
        try:
            self._write_gm(aligned, data)
        except Exception:
            self._lib.sim_hm_ipu_mem_free(self._handle, raw)
            raise
        self._pinned[entry] = (raw, aligned, size)
        self._pinned_bytes += size
        protected.add(entry)
        return aligned

    def pinned_keys(self, kind: str) -> set[str]:
        return {key for entry_kind, key in self._pinned if entry_kind == kind}

    def run(
        self,
        kernel_bytes: _BufferLike | None,
        var_specs: list[_VarSpec],
        out_sizes: list[int],
        lut_bytes: _BufferLike | None,
        *,
        ncore: int,
        readback_inputs: tuple[int, ...] = (),
        kernel_key: str | None = None,
        lut_key: str | None = None,
        out_targets: list[memoryview] | None = None,
        run_config: dict[str, int] | None = None,
        protect_readonly_gm: bool = False,
        protect_ro_indices: tuple[int, ...] = (),
        keep_outputs: bool = False,
        perf_profile: str | None = None,
        collect_trace: bool = False,
    ) -> tuple[int, list[bytes], int, float, int]:
        """Run one launch, reusing pinned GM entries and writing outputs into ``out_targets`` when given."""
        transient: list[int] = []
        protected: set[tuple[str, str]] = set()

        def alloc_transient(nbytes: int) -> int:
            raw, aligned = self._alloc_raw(nbytes)
            transient.append(raw)
            return aligned

        try:
            if kernel_key is not None:
                if kernel_bytes is None and self.has_pinned("kernel", kernel_key):
                    k_entry = ("kernel", kernel_key)
                    self._pinned.move_to_end(k_entry)
                    protected.add(k_entry)
                    _raw, kernel_dev_addr, kernel_size = self._pinned[k_entry]
                else:
                    if kernel_bytes is None:
                        raise RuntimeError(f"Kernel key {kernel_key} is not pinned")
                    kernel_size = len(kernel_bytes)
                    kernel_dev_addr = self._pin("kernel", kernel_key, kernel_bytes, protected)
            else:
                if kernel_bytes is None:
                    raise RuntimeError("kernel_bytes is required when kernel_key is omitted")
                kernel_size = len(kernel_bytes)
                kernel_dev_addr = alloc_transient(kernel_size)
                self._write_gm(kernel_dev_addr, kernel_bytes)
            kernel_rv_base = self._gm_to_rv(kernel_dev_addr)

            var_rv_addrs: list[int] = []
            input_addrs: list[int] = []
            input_sizes: list[int] = []
            for spec in var_specs:
                kind = spec[0]
                if kind == "data":
                    data = spec[1]
                    addr = alloc_transient(len(data))
                    self._write_gm(addr, data)
                    size = len(data)
                elif kind == "zero":
                    size = int(spec[1])
                    addr = alloc_transient(size)
                    self._write_gm_zero(addr, size)
                elif kind == "pinned":
                    _, key, data, size = spec
                    if data is not None:
                        addr = self._pin("weight", key, data, protected)
                    else:
                        w_entry = ("weight", key)
                        if w_entry not in self._pinned:
                            raise RuntimeError(f"Pinned weight {key} missing from device runtime")
                        self._pinned.move_to_end(w_entry)
                        protected.add(w_entry)
                        addr = self._pinned[w_entry][1]
                elif kind == "handle":
                    _, handle, expected_size = spec
                    entry = self._buffers.get(handle)
                    if entry is None:
                        raise RuntimeError(f"DeviceBuffer {handle!r} is not live in DeviceRuntime")
                    _raw, addr, size = entry
                    if size != int(expected_size):
                        raise RuntimeError(f"DeviceBuffer {handle!r} size mismatch ({size} != {expected_size})")
                else:
                    raise ValueError(f"Unknown variable buffer spec kind: {kind!r}")
                input_addrs.append(addr)
                input_sizes.append(size)
                var_rv_addrs.append(self._gm_to_rv(addr))

            out_dev_addrs: list[int] = []
            out_allocs: list[tuple[int, int, int]] = []
            for out_size in out_sizes:
                raw, addr = self._alloc_raw(out_size)
                transient.append(raw)
                if out_size:
                    self._write_gm_zero(addr, out_size)
                out_allocs.append((raw, addr, out_size))
                out_dev_addrs.append(addr)
                var_rv_addrs.append(self._gm_to_rv(addr))

            var_table_bytes = struct.pack(f"<{len(var_rv_addrs)}Q", *var_rv_addrs)
            var_table_dev = alloc_transient(len(var_table_bytes))
            self._write_gm(var_table_dev, var_table_bytes)
            var_table_rv = self._gm_to_rv(var_table_dev)

            const_table_rv = 0
            const_count = 0
            lut_rv_addr = 0
            lut_size = 0
            if lut_key is not None and (lut_bytes is not None or self.has_pinned("lut", lut_key)):
                if lut_bytes is not None:
                    lut_dev = self._pin("lut", lut_key, lut_bytes, protected)
                    lut_size = len(lut_bytes)
                else:
                    l_entry = ("lut", lut_key)
                    self._pinned.move_to_end(l_entry)
                    protected.add(l_entry)
                    _lut_raw, lut_dev, lut_size = self._pinned[l_entry]
                lut_rv_addr = self._gm_to_rv(lut_dev)
                const_table_bytes = struct.pack("<Q", lut_rv_addr)
                const_table_dev = self._pin("const_table", lut_key, const_table_bytes, protected)
                const_table_rv = self._gm_to_rv(const_table_dev)
                const_count = 1
            elif lut_bytes is not None:
                lut_size = len(lut_bytes)
                lut_dev = alloc_transient(lut_size)
                self._write_gm(lut_dev, lut_bytes)
                lut_rv_addr = self._gm_to_rv(lut_dev)
                const_table_bytes = struct.pack("<Q", lut_rv_addr)
                const_table_dev = alloc_transient(len(const_table_bytes))
                self._write_gm(const_table_dev, const_table_bytes)
                const_table_rv = self._gm_to_rv(const_table_dev)
                const_count = 1

            param_block = struct.pack(
                "<8Q",
                0,
                6,
                var_table_rv,
                len(var_rv_addrs),
                const_table_rv,
                const_count,
                ncore,
                len(var_specs),  # physical inputs, including the SDK scratch slot
            )
            param_dev = alloc_transient(len(param_block))
            self._write_gm(param_dev, param_block)
            param_rv = self._gm_to_rv(param_dev)

            launch = _LaunchInfo(
                stream_id=0,
                kernel_addr=kernel_dev_addr,
                kernel_size=kernel_size,
                param_addr0=param_rv,
                param_addr1=param_rv,
                param_size=8,
                ilm_mode=1,
                core_num=ncore,
                tile_num=4,
            )

            self.last_pipe_stats = ()
            self.last_diagnostics = ()
            self.last_output_handles = ()
            self.last_trace_bytes = b""
            if hasattr(self._lib, "xh2_sim_load_perf_profile"):
                if perf_profile:
                    if self._lib.xh2_sim_load_perf_profile(os.fsencode(perf_profile)) != 0:
                        raise RuntimeError(f"Failed to load XH2 perf profile: {perf_profile}")
            guard_active = protect_readonly_gm and hasattr(self._lib, "xh2_sim_add_ro_range")
            try:
                if guard_active:
                    self._lib.xh2_sim_clear_ro_ranges(self._handle)
                    self._lib.xh2_sim_add_ro_range(self._handle, kernel_rv_base, kernel_size, b"kernel")
                    self._lib.xh2_sim_add_ro_range(self._handle, var_table_rv, len(var_table_bytes), b"var_table")
                    self._lib.xh2_sim_add_ro_range(self._handle, param_rv, len(param_block), b"param_block")
                    if lut_rv_addr and lut_size:
                        self._lib.xh2_sim_add_ro_range(self._handle, lut_rv_addr, lut_size, b"lut")
                        self._lib.xh2_sim_add_ro_range(self._handle, const_table_rv, 8, b"const_table")
                    for idx in protect_ro_indices:
                        if 0 <= idx < len(var_rv_addrs) and input_sizes[idx] > 0:
                            self._lib.xh2_sim_add_ro_range(
                                self._handle, var_rv_addrs[idx], input_sizes[idx], f"slot[{idx}]".encode()
                            )
                if run_config is not None and hasattr(self._lib, "xh2_sim_run_launch"):
                    cfg = _Xh2SimConfig(struct_size=ctypes.sizeof(_Xh2SimConfig), **run_config)
                    res = _Xh2SimRunResult(struct_size=ctypes.sizeof(_Xh2SimRunResult))
                    t0 = time.perf_counter()
                    ret = int(
                        self._lib.xh2_sim_run_launch(
                            self._handle, ctypes.byref(launch), ctypes.byref(cfg), ctypes.byref(res)
                        )
                    )
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    latency = int(res.latency_cycles)
                    self.last_diagnostics = collect_diag_events(self._lib)
                    if ret == 0 and run_config.get("profiling"):
                        self.last_pipe_stats = collect_pipe_stats(self._lib)
                        if collect_trace:
                            if not self.last_engine_names:
                                self.last_engine_names = collect_engine_names(self._lib)
                            self.last_trace_bytes = collect_trace_events_bytes(self._lib)
                else:
                    has_core_cyc = hasattr(self._lib, "sim_get_core_end_cyc")
                    cyc_before = int(self._lib.sim_get_core_end_cyc()) if has_core_cyc else 0
                    t0 = time.perf_counter()
                    ret = int(self._lib.sim_hm_ipu_submit(self._handle, ctypes.byref(launch)))
                    if ret == 0:
                        # The HAL join is a no-op in synchronous mode. In async mode it owns
                        # the kernel lifetime, including the buffers and the returned status.
                        stream = _StreamInfo(stream_id=launch.stream_id)
                        ret = int(self._lib.sim_hm_ipu_join(self._handle, ctypes.byref(stream)))
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0

                    latency = 0
                    if hasattr(self._lib, "sim_get_last_kernel_latency"):
                        latency = int(self._lib.sim_get_last_kernel_latency())
                    if latency == 0 and has_core_cyc and ret == 0:
                        cyc_after = int(self._lib.sim_get_core_end_cyc())
                        if cyc_after >= cyc_before:
                            latency = cyc_after - cyc_before
            finally:
                if guard_active and hasattr(self._lib, "xh2_sim_clear_ro_ranges"):
                    self._lib.xh2_sim_clear_ro_ranges(self._handle)

            outputs: list[bytes] = []
            if ret == 0:
                target_idx = 0
                if keep_outputs:
                    kept_raws = {raw for raw, _, _ in out_allocs}
                    transient[:] = [r for r in transient if r not in kept_raws]
                    self.last_output_handles = tuple(
                        self._register_buffer(raw, addr, out_size) for raw, addr, out_size in out_allocs
                    )
                else:
                    for out_dev, out_size in zip(out_dev_addrs, out_sizes):
                        if out_targets is not None:
                            self._read_gm_into(out_dev, out_targets[target_idx])
                            target_idx += 1
                        else:
                            buf = bytearray(out_size)
                            self._read_gm_into(out_dev, buf)
                            outputs.append(bytes(buf))
                for index in readback_inputs:
                    size = input_sizes[index]
                    if out_targets is not None:
                        self._read_gm_into(input_addrs[index], out_targets[target_idx])
                        target_idx += 1
                    else:
                        buf = bytearray(size)
                        self._read_gm_into(input_addrs[index], buf)
                        outputs.append(bytes(buf))
            return ret, outputs, latency, elapsed_ms, kernel_rv_base
        finally:
            for raw_addr in reversed(transient):
                self._lib.sim_hm_ipu_mem_free(self._handle, raw_addr)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            for raw_addr, _aligned, _size in reversed(self._buffers.values()):
                self._lib.sim_hm_ipu_mem_free(self._handle, raw_addr)
            self._buffers.clear()
            for raw_addr, _aligned, _size in reversed(self._pinned.values()):
                self._lib.sim_hm_ipu_mem_free(self._handle, raw_addr)
            self._pinned.clear()
            self._pinned_bytes = 0
        finally:
            self._lib.sim_hm_ipu_destroy(self._handle)


def execute(
    lib: ctypes.CDLL,
    kernel_bytes: _BufferLike,
    var_payloads: list[_BufferLike | int],
    out_sizes: list[int],
    lut_bytes: _BufferLike | None,
    *,
    ncore: int,
    readback_inputs: tuple[int, ...] = (),
) -> tuple[int, list[bytes], int, float, int]:
    """Return output buffers followed by optional input snapshots from the completed launch."""
    var_specs: list[_VarSpec] = [("zero", p) if isinstance(p, int) else ("data", p) for p in var_payloads]
    runtime = DeviceRuntime(lib)
    try:
        return runtime.run(kernel_bytes, var_specs, out_sizes, lut_bytes, ncore=ncore, readback_inputs=readback_inputs)
    finally:
        runtime.close()
