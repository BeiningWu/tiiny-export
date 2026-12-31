"""Process boundary for ISIM. A failed native launch cannot corrupt the Python caller."""

from __future__ import annotations

import atexit
import ctypes
import hashlib
import json
import mmap
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass
from functools import lru_cache
from multiprocessing import resource_tracker, shared_memory
from pathlib import Path

from . import target
from .isim_abi import DeviceBufferRef
from .isim_runtime import DeviceRuntime, decode_trace_events, execute, open_runtime


@dataclass(frozen=True)
class Execution:
    returncode: int
    outputs: tuple[bytes, ...] = ()
    elapsed_ms: float = 0
    latency_cycles: int = 0
    kernel_rv_base: int = 0
    version: str = "unknown"
    capabilities: tuple[str, ...] = ()
    stdout: str = ""
    stderr: str = ""
    startup_ms: float = 0
    pid: int | None = None
    failure_stage: str | None = None
    pipe_stats: tuple[dict[str, object], ...] = ()
    diagnostics: tuple[dict[str, object], ...] = ()
    output_handles: tuple[str, ...] = ()
    trace_events: tuple[dict[str, object], ...] = ()


_native_config = None
_native_runtime = None


def _library_id(path: Path) -> tuple:
    stat = path.stat()
    return path, stat.st_dev, stat.st_ino, stat.st_ctime_ns, stat.st_size


def in_process(
    lib_path: Path,
    settings: dict[str, str],
    kernel: Path,
    inputs,
    sizes,
    lut,
    ncore: int,
    *,
    readback_inputs: tuple[int, ...] = (),
) -> Execution:
    """Native ISIM caches its environment. A host can own only one fixed configuration."""
    global _native_config, _native_runtime
    config = (_library_id(lib_path), settings)
    with target._ENV_LOCK:
        if _native_config is not None and _native_config != config:
            raise ValueError("ISIM configuration already pinned in this process. Use in_process=False")
        if _native_runtime is None and hasattr(os, "RTLD_NOLOAD"):
            try:
                ctypes.CDLL(str(lib_path), mode=os.RTLD_NOLOAD)
            except OSError:
                pass
            else:
                raise RuntimeError("ISIM was loaded outside the runner. Use in_process=False for isolated options")
        previous = {name: os.environ.get(name) for name in settings}
        try:
            os.environ.update(settings)
            if _native_runtime is None:
                _native_runtime = open_runtime(lib_path)
                _native_config = config
            lib, version, features = _native_runtime
            ret, raw, cycles, elapsed, base = execute(
                lib, kernel.read_bytes(), inputs, sizes, lut, ncore=ncore, readback_inputs=readback_inputs
            )
            return Execution(
                ret,
                tuple(raw),
                elapsed,
                cycles,
                base,
                version,
                features,
                pid=os.getpid(),
                failure_stage="execution" if ret else None,
            )
        finally:
            for name, value in previous.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value


def _text(value: bytes | str | None) -> str:
    return value.decode(errors="replace") if isinstance(value, bytes) else value or ""


_WORKER = [sys.executable, "-m", "tiiny_kernels.xh2.isim_worker"]

_DYNAMIC_CONFIG_KEYS = frozenset(
    {
        "ISIM_THREAD_CONFIG",
        "ISIM_PROFILING",
        "ISIM_CHECK_DONE",
        "ERROR_REPEAT_DONE",
        "SHOW_DONE_LEFT",
        "ISIM_CHECK_LANE",
        "ISIM_XH2_RV0_ONLY",
        "ISIM_CHECK_SM_HAZARD",
        "ISIM_SM_POISON",
        "ISIM_PROTECT_RO_GM",
        "ISIM_TIMEOUT",
        "ISIM_SHOW_LAUNCH",
        "XH2_PERF_PROFILE",
    }
)


def _base_env(env: dict[str, str]) -> dict[str, str]:
    return {k: v for k, v in env.items() if k not in _DYNAMIC_CONFIG_KEYS}


def _extract_run_config(settings: dict[str, str]) -> dict[str, int]:
    sm_raw = settings.get("ISIM_CHECK_SM_HAZARD", "0")
    sm_hazard = -1 if sm_raw == "auto" else int(sm_raw, 0)
    return {
        "thread_config": int(settings.get("ISIM_THREAD_CONFIG", "0x2000"), 0),
        "profiling": int(settings.get("ISIM_PROFILING", "0"), 0),
        "check_done": int(settings.get("ISIM_CHECK_DONE", "1"), 0),
        "error_repeat_done": int(settings.get("ERROR_REPEAT_DONE", "1"), 0),
        "show_done_left": int(settings.get("SHOW_DONE_LEFT", "1"), 0),
        "check_lane": int(settings.get("ISIM_CHECK_LANE", "1"), 0),
        "rv0_only": int(settings.get("ISIM_XH2_RV0_ONLY", "0"), 0),
        "check_sm_hazard": sm_hazard,
        "show_launch": int(settings.get("ISIM_SHOW_LAUNCH", "0"), 0),
        "timeout_ms": int(settings.get("ISIM_TIMEOUT", "60000"), 0),
        "sm_poison": int(settings.get("ISIM_SM_POISON", "-1"), 0),
        "reserved": 0,
    }


def _content_key(data: bytes | bytearray | memoryview) -> str:
    mv = memoryview(data).cast("B")
    return f"{mv.nbytes}:{hashlib.blake2b(mv, digest_size=16).hexdigest()}"


def _copy_into(dst: memoryview, offset: int, data: bytes | bytearray | memoryview) -> int:
    mv = memoryview(data).cast("B")
    end = offset + mv.nbytes
    if mv.nbytes:
        dst[offset:end] = mv
    return end


class SimSession:
    """Reuse an isolated worker for sequential runs with identical native settings."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active = False
        self._proc: subprocess.Popen | None = None
        self._env: dict[str, str] | None = None
        self._supports_dynamic_config: bool = False
        self._resources = ExitStack()
        self._pinned_weights: set[str] = set()
        self._pinned_luts: set[str] = set()
        self._pinned_kernels: set[str] = set()
        self._generation: int = 0
        self._live_buffers: set[str] = set()

    def __enter__(self) -> SimSession:
        with self._lock:
            if self._active:
                raise RuntimeError("SimSession is already open")
            self._active = True
        return self

    def __exit__(self, *exc) -> None:
        with self._lock:
            self._active = False
            self._stop()

    def _stop(self) -> None:
        if self._proc is not None:
            self._channel.close()
            try:
                self._proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
            self._proc = None
            self._env = None
        self._supports_dynamic_config = False
        self._pinned_weights.clear()
        self._pinned_luts.clear()
        self._pinned_kernels.clear()
        self._live_buffers.clear()
        self._generation += 1
        self._resources.close()

    def _is_buffer_live(self, handle: str, generation: int) -> bool:
        with self._lock:
            return (
                self._active
                and self._proc is not None
                and self._proc.poll() is None
                and self._generation == generation
                and handle in self._live_buffers
            )

    def _control(self, root: Path, timeout: float = 30.0) -> tuple[int, str, str]:
        try:
            self._channel.settimeout(timeout)
            self._channel.sendall(json.dumps(str(root)).encode() + b"\n")
            ack = self._channel.recv(1)
        except TimeoutError:
            self._proc.kill()
            self._proc.wait()
            out, err = self._drain(self._out), self._drain(self._err)
            self._stop()
            return 124, out, err
        except ConnectionError:
            ack = b""
        if not ack:
            try:
                self._proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
        rc = ack[0] if ack else (self._proc.returncode or 1)
        out, err = self._drain(self._out), self._drain(self._err)
        if rc:
            self._stop()
        return rc, out, err

    def _read_buffer(self, handle: str, size: int, generation: int) -> bytes:
        with self._lock:
            if (
                not self._active
                or self._proc is None
                or self._proc.poll() is not None
                or self._generation != generation
                or handle not in self._live_buffers
            ):
                raise RuntimeError("DeviceBuffer is no longer valid (released, session restarted, or closed)")
            with tempfile.TemporaryDirectory(prefix="tk_isim_rb_") as tmp:
                root = Path(tmp)
                transport, transport_meta, in_buf, out_buf, ipc_stack = _open_ipc(root, 0, size)
                with ipc_stack:
                    try:
                        job = {
                            "op": "read_buffer",
                            "handle": handle,
                            "size": size,
                            "transport": transport,
                            **transport_meta,
                        }
                        (root / "job.json").write_text(json.dumps(job))
                        rc, out, err = self._control(root)
                        if rc != 0:
                            raise RuntimeError(f"Failed to read DeviceBuffer {handle}: {err or out}")
                        return bytes(out_buf[:size])
                    finally:
                        in_buf.release()
                        out_buf.release()

    def _free_buffer(self, handle: str, generation: int) -> None:
        with self._lock:
            if (
                not self._active
                or self._proc is None
                or self._proc.poll() is not None
                or self._generation != generation
                or handle not in self._live_buffers
            ):
                return
            self._live_buffers.discard(handle)
            with tempfile.TemporaryDirectory(prefix="tk_isim_fb_") as tmp:
                root = Path(tmp)
                (root / "job.json").write_text(json.dumps({"op": "free_buffer", "handle": handle}))
                self._control(root)

    def _start(self, env) -> None:
        with ExitStack() as resources:
            self._out = resources.enter_context(tempfile.TemporaryFile())
            self._err = resources.enter_context(tempfile.TemporaryFile())
            parent, child = socket.socketpair()
            self._channel = resources.enter_context(parent)
            with child:
                self._proc = subprocess.Popen(
                    [*_WORKER, "--serve", str(child.fileno())],
                    env=env,
                    pass_fds=(child.fileno(),),
                    stdin=subprocess.DEVNULL,
                    stdout=self._out,
                    stderr=self._err,
                )
            self._resources = resources.pop_all()
            self._env = env

    @staticmethod
    def _drain(stream) -> str:
        stream.seek(0)
        data = stream.read()
        stream.seek(0)
        stream.truncate()
        return _text(data)

    def _same_worker_env(self, env: dict[str, str]) -> bool:
        if self._env is None:
            return False
        if self._supports_dynamic_config and not env.get("ISIM_DUMP_AICORE") and not env.get("LOG_HM_SIM_OUT"):
            return _base_env(self._env) == _base_env(env)
        return self._env == env

    def _submit(self, root: Path, env: dict[str, str], timeout: float) -> subprocess.CompletedProcess:
        with self._lock:
            if not self._active:
                raise RuntimeError("Use SimSession inside a with block")
            identity = _library_id(Path(env["ISIM_LIB_PATH"]))
            if self._proc and (
                self._proc.poll() is not None or not self._same_worker_env(env) or self._identity != identity
            ):
                self._stop()
            if self._proc is None:
                self._start(env)
                self._identity = identity
            try:
                self._channel.settimeout(timeout)
                self._channel.sendall(json.dumps(str(root)).encode() + b"\n")
                ack = self._channel.recv(1)
            except TimeoutError:
                self._proc.kill()
                self._proc.wait()
                out, err = self._drain(self._out), self._drain(self._err)
                self._stop()
                raise subprocess.TimeoutExpired(_WORKER, timeout, output=out, stderr=err) from None
            except ConnectionError:
                ack = b""
            if not ack:
                # Do not replay a job after native failure, even if no result was published.
                try:
                    self._proc.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait()
            rc = ack[0] if ack else (self._proc.returncode or 1)
            result = subprocess.CompletedProcess(_WORKER, rc, self._drain(self._out), self._drain(self._err))
            if rc or env.get("ISIM_DUMP_AICORE") or env.get("LOG_HM_SIM_OUT"):
                self._stop()
            return result


def _unlink_quiet(shm: shared_memory.SharedMemory) -> None:
    try:
        shm.unlink()
    except FileNotFoundError:
        pass


def _open_ipc(
    root: Path, total_in: int, total_out: int
) -> tuple[str, dict[str, str], memoryview, memoryview, ExitStack]:
    stack = ExitStack()
    try:
        in_shm = shared_memory.SharedMemory(create=True, size=max(1, total_in))
        stack.callback(_unlink_quiet, in_shm)
        stack.callback(in_shm.close)
        out_shm = shared_memory.SharedMemory(create=True, size=max(1, total_out))
        stack.callback(_unlink_quiet, out_shm)
        stack.callback(out_shm.close)
        return "shm", {"in_shm": in_shm.name, "out_shm": out_shm.name}, in_shm.buf, out_shm.buf, stack
    except OSError:
        stack.close()
    stack = ExitStack()
    in_path = root / "in.bin"
    out_path = root / "out.bin"
    in_file = stack.enter_context(in_path.open("w+b"))
    in_file.truncate(max(1, total_in))
    in_mm = stack.enter_context(mmap.mmap(in_file.fileno(), max(1, total_in)))
    out_file = stack.enter_context(out_path.open("w+b"))
    out_file.truncate(max(1, total_out))
    out_mm = stack.enter_context(mmap.mmap(out_file.fileno(), max(1, total_out)))
    return "file", {"in_file": "in.bin", "out_file": "out.bin"}, memoryview(in_mm), memoryview(out_mm), stack


_DEFAULT_SESSIONS_LOCK = threading.Lock()
_DEFAULT_SESSIONS: deque[SimSession] = deque()
_MAX_IDLE_SESSIONS = 4


def _acquire_default_session() -> SimSession:
    with _DEFAULT_SESSIONS_LOCK:
        if _DEFAULT_SESSIONS:
            return _DEFAULT_SESSIONS.popleft()
    sess = SimSession()
    sess.__enter__()
    return sess


def _release_default_session(sess: SimSession) -> None:
    alive = sess._proc is not None and sess._proc.poll() is None
    if alive:
        with _DEFAULT_SESSIONS_LOCK:
            if len(_DEFAULT_SESSIONS) < _MAX_IDLE_SESSIONS:
                _DEFAULT_SESSIONS.append(sess)
                return
    sess.__exit__(None, None, None)


def _close_default_sessions() -> None:
    with _DEFAULT_SESSIONS_LOCK:
        sessions = list(_DEFAULT_SESSIONS)
        _DEFAULT_SESSIONS.clear()
    for sess in sessions:
        sess.__exit__(None, None, None)


atexit.register(_close_default_sessions)


def isolated(
    lib_path: Path,
    settings: dict[str, str],
    kernel: Path,
    inputs,
    sizes,
    lut,
    ncore: int,
    *,
    session: SimSession | None = None,
    readback_inputs: tuple[int, ...] = (),
    weight_indices: tuple[int, ...] = (),
    kernel_key: str | None = None,
    protect_ro_indices: tuple[int, ...] = (),
    keep_outputs: bool = False,
    perf_profile: str | None = None,
    collect_trace: bool = False,
) -> Execution:
    with target._ENV_LOCK:
        env = {**os.environ, **settings, "ISIM_LIB_PATH": str(lib_path)}
        allow_pool = os.environ.get("TIINY_KERNELS_ISIM_NO_POOL") != "1"
    if (
        session is None
        and lib_path.is_file()
        and not env.get("ISIM_DUMP_AICORE")
        and not env.get("LOG_HM_SIM_OUT")
        and allow_pool
    ):
        pooled = _acquire_default_session()
        try:
            return isolated(
                lib_path,
                settings,
                kernel,
                inputs,
                sizes,
                lut,
                ncore,
                session=pooled,
                readback_inputs=readback_inputs,
                weight_indices=weight_indices,
                kernel_key=kernel_key,
                protect_ro_indices=protect_ro_indices,
                keep_outputs=keep_outputs,
                perf_profile=perf_profile,
                collect_trace=collect_trace,
            )
        finally:
            _release_default_session(pooled)
    for name, path in (("LD_LIBRARY_PATH", lib_path.parent), ("PYTHONPATH", Path(__file__).resolve().parents[2])):
        paths = env.get(name, "").split(os.pathsep)
        env[name] = os.pathsep.join([str(path), *(p for p in paths if p and p != str(path))])

    can_pin = session is not None and not env.get("ISIM_DUMP_AICORE") and not env.get("LOG_HM_SIM_OUT")
    can_reuse = (
        can_pin
        and session._proc is not None
        and session._proc.poll() is None
        and session._same_worker_env(env)
        and session._identity == _library_id(lib_path)
    )
    if any(isinstance(p, DeviceBufferRef) for p in inputs) and not can_reuse:
        raise RuntimeError("Cannot pass DeviceBuffer to a launch that would restart the SimSession worker")
    weight_set = set(weight_indices) - set(readback_inputs)
    known_weights = set(session._pinned_weights) if can_reuse else set()
    known_luts = set(session._pinned_luts) if can_reuse else set()
    known_kernels = set(session._pinned_kernels) if can_reuse else set()

    input_plan: list[dict[str, object]] = []
    uploads: list[tuple[int, bytes | bytearray | memoryview]] = []
    total_in = 0
    for index, payload in enumerate(inputs):
        if isinstance(payload, DeviceBufferRef):
            input_plan.append({"kind": "handle", "handle": payload.handle, "size": payload.mem_size})
            continue
        if isinstance(payload, int):
            input_plan.append({"kind": "zero", "size": payload})
            continue
        size = len(payload)
        if can_pin and index in weight_set:
            key = _content_key(payload)
            if key in known_weights:
                input_plan.append({"kind": "pinned", "key": key, "size": size})
                continue
            input_plan.append({"kind": "pin_upload", "key": key, "offset": total_in, "size": size})
            uploads.append((total_in, payload))
            total_in += size
            continue
        input_plan.append({"kind": "shm", "offset": total_in, "size": size})
        uploads.append((total_in, payload))
        total_in += size

    lut_plan: dict[str, object] | None = None
    if lut is not None:
        if can_pin:
            lut_key = _content_key(lut)
            if lut_key in known_luts:
                lut_plan = {"kind": "pinned", "key": lut_key}
            else:
                lut_plan = {"kind": "shm", "offset": total_in, "size": len(lut), "key": lut_key}
                uploads.append((total_in, lut))
                total_in += len(lut)
        else:
            lut_plan = {"kind": "shm", "offset": total_in, "size": len(lut)}
            uploads.append((total_in, lut))
            total_in += len(lut)

    out_plan: list[dict[str, int]] = []
    total_out = 0
    if not keep_outputs:
        for size in sizes:
            out_plan.append({"offset": total_out, "size": size})
            total_out += size
    for index in readback_inputs:
        payload = inputs[index]
        if isinstance(payload, DeviceBufferRef):
            size = payload.mem_size
        elif isinstance(payload, int):
            size = payload
        else:
            size = len(payload)
        out_plan.append({"offset": total_out, "size": size})
        total_out += size

    with tempfile.TemporaryDirectory(prefix="tk_isim_") as tmp:
        root = Path(tmp)
        transport, transport_meta, in_buf, out_buf, ipc_stack = _open_ipc(root, total_in, total_out)
        with ipc_stack:
            try:
                for offset, payload in uploads:
                    _copy_into(in_buf, offset, payload)
                timeout = int(settings["ISIM_TIMEOUT"]) / 1000 + 2.0
                job: dict[str, object] = dict(
                    op="launch",
                    lib=str(lib_path),
                    kernel=str(kernel),
                    kernel_key=kernel_key if can_pin else None,
                    kernel_cached=bool(can_pin and kernel_key is not None and kernel_key in known_kernels),
                    transport=transport,
                    **transport_meta,
                    inputs=input_plan,
                    outputs=out_plan,
                    sizes=list(sizes),
                    lut=lut_plan,
                    readback_inputs=list(readback_inputs),
                    ncore=ncore,
                    run_config=_extract_run_config(settings),
                    protect_readonly_gm=settings.get("ISIM_PROTECT_RO_GM", "0") != "0",
                    protect_ro_indices=list(protect_ro_indices),
                    keep_outputs=bool(keep_outputs),
                    perf_profile=perf_profile or settings.get("XH2_PERF_PROFILE") or None,
                    collect_trace=bool(collect_trace),
                    dispatched=time.perf_counter(),
                )
                (root / "job.json").write_text(json.dumps(job))
                try:
                    if session is None:
                        proc = subprocess.run(
                            [*_WORKER, str(root)],
                            env=env,
                            capture_output=True,
                            text=True,
                            errors="replace",
                            timeout=timeout,
                            check=False,
                        )
                    else:
                        proc = session._submit(root, env, timeout)
                except subprocess.TimeoutExpired as exc:
                    proc = subprocess.CompletedProcess(_WORKER, 124, _text(exc.stdout), _text(exc.stderr))
                meta_path = root / "result.json"
                meta = json.loads(meta_path.read_bytes()) if meta_path.is_file() else {}
                if "configuration_error" in meta:
                    raise RuntimeError(meta["configuration_error"])
                code = proc.returncode or meta.get("returncode", 1)
                if proc.returncode == 1 and meta.get("returncode"):
                    code = meta["returncode"]
                stage = None
                if code:
                    stage = "startup" if not meta else "teardown" if meta.get("returncode") == 0 else "execution"
                    if proc.returncode == 124:
                        proc.stderr += f"\nISIM worker timed out during {stage}"
                elif can_pin and session._proc is not None:
                    session._supports_dynamic_config = "dynamic_config" in meta.get("capabilities", ())
                    session._pinned_weights = set(meta.get("pinned_weights", ()))
                    session._pinned_luts = set(meta.get("pinned_luts", ()))
                    session._pinned_kernels = set(meta.get("pinned_kernels", ()))
                    session._live_buffers.update(meta.get("output_handles", ()))
                outputs = (
                    tuple(bytes(out_buf[slot["offset"] : slot["offset"] + slot["size"]]) for slot in out_plan)
                    if code == 0
                    else ()
                )
                trace_events: tuple[dict[str, object], ...] = ()
                trace_file = meta.get("trace_events_file")
                if code == 0 and trace_file:
                    tf_path = root / str(trace_file)
                    if tf_path.is_file():
                        raw_eng = meta.get("engine_names") or {}
                        eng_names = {int(k): str(v) for k, v in raw_eng.items()}
                        trace_events = decode_trace_events(tf_path.read_bytes(), eng_names)
                return Execution(
                    code,
                    outputs,
                    meta.get("elapsed_ms", 0.0),
                    meta.get("latency_cycles", 0),
                    meta.get("kernel_rv_base", 0),
                    meta.get("version", "unknown"),
                    tuple(meta.get("capabilities", ())),
                    proc.stdout,
                    proc.stderr,
                    meta.get("startup_ms", 0.0),
                    meta.get("pid"),
                    stage,
                    tuple(meta.get("pipe_stats", ())),
                    tuple(meta.get("diagnostics", ())),
                    tuple(meta.get("output_handles", ())),
                    trace_events,
                )
            finally:
                in_buf.release()
                out_buf.release()


def _publish(path: Path, meta: dict) -> None:
    # A hard timeout can terminate the worker in the middle of a write.
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta))
    tmp.replace(path)


def _attach_ipc(root: Path, job: dict) -> tuple[memoryview, memoryview, ExitStack]:
    stack = ExitStack()
    if job.get("transport") == "shm":
        in_shm = shared_memory.SharedMemory(name=job["in_shm"])
        resource_tracker.unregister(in_shm._name, "shared_memory")
        stack.callback(in_shm.close)
        out_shm = shared_memory.SharedMemory(name=job["out_shm"])
        resource_tracker.unregister(out_shm._name, "shared_memory")
        stack.callback(out_shm.close)
        return in_shm.buf, out_shm.buf, stack
    in_file = stack.enter_context((root / job["in_file"]).open("rb"))
    in_mm = stack.enter_context(mmap.mmap(in_file.fileno(), 0, access=mmap.ACCESS_READ))
    out_file = stack.enter_context((root / job["out_file"]).open("r+b"))
    out_mm = stack.enter_context(mmap.mmap(out_file.fileno(), 0))
    return memoryview(in_mm), memoryview(out_mm), stack


def _run(
    root: Path, load=open_runtime, runtime: DeviceRuntime | None = None, *, keep_runtime: bool = False
) -> tuple[int, DeviceRuntime | None]:
    job = json.loads((root / "job.json").read_bytes())
    result = root / "result.json"
    op = job.get("op", "launch")
    if op == "free_buffer":
        if runtime is None:
            _publish(result, {"returncode": 1})
            return 1, runtime
        runtime.free_buffer(job["handle"])
        _publish(result, {"returncode": 0})
        return 0, runtime
    if op == "read_buffer":
        if runtime is None:
            _publish(result, {"returncode": 1})
            return 1, runtime
        in_buf, out_buf, ipc_stack = _attach_ipc(root, job)
        with ipc_stack:
            view = out_buf[: int(job["size"])]
            try:
                runtime.read_buffer_into(job["handle"], view)
            finally:
                view.release()
                in_buf.release()
                out_buf.release()
        _publish(result, {"returncode": 0})
        return 0, runtime
    try:
        lib, version, features = load(Path(job["lib"]))
    except (OSError, AttributeError, RuntimeError) as exc:
        _publish(result, {"configuration_error": str(exc)})
        return 1, runtime
    startup_ms = (time.perf_counter() - job["dispatched"]) * 1000
    meta = dict(version=version, capabilities=features, startup_ms=startup_ms, pid=os.getpid())
    _publish(result, meta)
    kernel_key = job.get("kernel_key")
    in_buf, out_buf, ipc_stack = _attach_ipc(root, job)
    close_on_exit = runtime is None
    try:
        with ipc_stack:
            slices: list[memoryview] = []
            try:
                if runtime is None:
                    runtime = DeviceRuntime(lib)
                kernel_bytes = None
                if not (
                    kernel_key is not None and job.get("kernel_cached") and runtime.has_pinned("kernel", kernel_key)
                ):
                    kernel_bytes = Path(job["kernel"]).read_bytes()
                var_specs = []
                for spec in job["inputs"]:
                    kind = spec["kind"]
                    if kind == "zero":
                        var_specs.append(("zero", spec["size"]))
                    elif kind == "handle":
                        var_specs.append(("handle", spec["handle"], spec["size"]))
                    elif kind == "pinned":
                        var_specs.append(("pinned", spec["key"], None, spec["size"]))
                    elif kind == "pin_upload":
                        off, size = spec["offset"], spec["size"]
                        view = in_buf[off : off + size]
                        slices.append(view)
                        var_specs.append(("pinned", spec["key"], view, size))
                    else:
                        off, size = spec["offset"], spec["size"]
                        view = in_buf[off : off + size]
                        slices.append(view)
                        var_specs.append(("data", view))
                lut_plan = job.get("lut")
                lut_bytes = None
                lut_key = None
                if lut_plan is not None:
                    lut_key = lut_plan.get("key")
                    if lut_plan["kind"] != "pinned":
                        off, size = lut_plan["offset"], lut_plan["size"]
                        lut_bytes = in_buf[off : off + size]
                        slices.append(lut_bytes)
                out_targets = []
                for slot in job["outputs"]:
                    view = out_buf[slot["offset"] : slot["offset"] + slot["size"]]
                    slices.append(view)
                    out_targets.append(view)
                run_cfg = None
                if job.get("run_config") is not None and "dynamic_config" in features:
                    run_cfg = job["run_config"]
                    if run_cfg.get("rv0_only", 0) != 0 and "rv0_only" not in features:
                        raise RuntimeError(f"{job['lib']} lacks rv0_only support")
                    if run_cfg.get("check_sm_hazard", 0) > 0 and "check_sm_hazard" not in features:
                        raise RuntimeError(f"{job['lib']} lacks check_sm_hazard support")
                    if run_cfg.get("sm_poison", -1) >= 0 and "sm_poison" not in features:
                        raise RuntimeError(f"{job['lib']} lacks sm_poison support")
                if job.get("protect_readonly_gm") and "ro_gm_guard" not in features:
                    _publish(
                        result,
                        {
                            "configuration_error": (
                                f"{job['lib']} lacks ro_gm_guard support. "
                                "Set ISIM_LIB_PATH to a compatible xh2-sim build"
                            )
                        },
                    )
                    return 1, runtime
                ret, _outputs, cycles, elapsed, base = runtime.run(
                    kernel_bytes,
                    var_specs,
                    job["sizes"],
                    lut_bytes,
                    ncore=job["ncore"],
                    readback_inputs=tuple(job["readback_inputs"]),
                    kernel_key=kernel_key,
                    lut_key=lut_key,
                    out_targets=out_targets,
                    run_config=run_cfg,
                    protect_readonly_gm=bool(job.get("protect_readonly_gm", False)),
                    protect_ro_indices=tuple(job.get("protect_ro_indices", ())),
                    keep_outputs=bool(job.get("keep_outputs", False)),
                    perf_profile=job.get("perf_profile"),
                    collect_trace=bool(job.get("collect_trace", False)),
                )
                trace_events_file = None
                if ret == 0 and job.get("collect_trace") and runtime.last_trace_bytes:
                    trace_events_file = "trace_events.bin"
                    (root / trace_events_file).write_bytes(runtime.last_trace_bytes)
                meta.update(
                    returncode=ret,
                    elapsed_ms=elapsed,
                    latency_cycles=cycles,
                    kernel_rv_base=base,
                    pinned_weights=sorted(runtime.pinned_keys("weight")),
                    pinned_luts=sorted(runtime.pinned_keys("lut")),
                    pinned_kernels=sorted(runtime.pinned_keys("kernel")),
                    pipe_stats=list(runtime.last_pipe_stats),
                    diagnostics=list(runtime.last_diagnostics),
                    output_handles=list(runtime.last_output_handles),
                    trace_events_file=trace_events_file,
                    engine_names={str(k): v for k, v in runtime.last_engine_names.items()},
                )
                _publish(result, meta)
            finally:
                for view in slices:
                    view.release()
                in_buf.release()
                out_buf.release()
        # Transfer a new handle to the session only after the first job has released its buffers.
        if keep_runtime:
            close_on_exit = False
        return (0 if ret == 0 else 1), None if close_on_exit else runtime
    finally:
        if close_on_exit and runtime is not None:
            runtime.close()


def _serve(fd: int) -> int:
    # A dedicated control socket keeps native logs out of the job protocol.
    load = lru_cache(maxsize=1)(open_runtime)
    flush = ctypes.CDLL(None).fflush
    runtime: DeviceRuntime | None = None
    try:
        with socket.socket(fileno=fd) as channel, channel.makefile("rb") as requests:
            for message in requests:
                status, runtime = _run(Path(json.loads(message)), load, runtime, keep_runtime=True)
                sys.stdout.flush()
                sys.stderr.flush()
                flush(None)
                channel.sendall(bytes((status,)))
                if status:
                    return status
    finally:
        if runtime is not None:
            runtime.close()
    return 0


if __name__ == "__main__":
    if sys.argv[1] == "--serve":
        raise SystemExit(_serve(int(sys.argv[2])))
    rc, _rt = _run(Path(sys.argv[1]))
    raise SystemExit(rc)
