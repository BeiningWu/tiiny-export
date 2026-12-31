"""ISIM metadata, failure handling and symbol tests without a toolchain or simulator."""

import hashlib
import io
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def tk(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    import tiiny_kernels

    return tiiny_kernels


_ELF_SECTIONS = """Idx Name              Size     VMA              Type
  0                   00000000 0000000000000000
  1 KERNEL            0000b81c 0000000000040000 TEXT
  2 SHARED_MEMORY     00000080 0000000000040000 BSS
  3 .debug_info       002d82fc 0000000000000000 DEBUG
"""


@pytest.mark.parametrize("section", [".got", ".got.plt"])
def test_direct_link_rejects_external_pointer_tables(tk, section):
    from tiiny_kernels.xh2.isim_link import _check_kernel_sections

    _check_kernel_sections(_ELF_SECTIONS + f"  4 {section} 00000000 000000000004b820 DATA")
    with pytest.raises(ValueError, match="static constexpr.*reference") as error:
        _check_kernel_sections(_ELF_SECTIONS + f"  4 {section} 00000010 000000000004b820 DATA")
    assert f"{section} outside KERNEL" in str(error.value)


def test_direct_link_requires_a_kernel_section(tk):
    from tiiny_kernels.xh2.isim_link import _check_kernel_sections

    for invalid in ("", _ELF_SECTIONS.replace("0000b81c", "00000000")):
        with pytest.raises(ValueError, match="nonempty KERNEL"):
            _check_kernel_sections(invalid)


def test_direct_link_checks_sections_before_copy_and_reuses_valid_links(tk, tmp_path, monkeypatch):
    from tiiny_kernels.xh2 import isim_link as link

    bundle = SimpleNamespace(directory=tmp_path, digest="fixture", info=SimpleNamespace(symbol="probe"))
    deps = SimpleNamespace(key="headers", verify=lambda *_: None)
    monkeypatch.setattr(link, "load_bundle", lambda _: bundle)
    monkeypatch.setattr(link, "DependencyCache", lambda *_: SimpleNamespace(resolve=lambda *_: deps))
    monkeypatch.setattr(link.sdk, "tool_path", lambda name: name)
    monkeypatch.setattr(link.sdk, "cc_flags", lambda **_: ["hdplc++"])
    monkeypatch.setattr(link.sdk, "hdpl_root", lambda: tmp_path)
    monkeypatch.setattr(link, "_file_identity", lambda path: (0,))
    events = []
    sections = _ELF_SECTIONS + "  4 .got 00000010 000000000004b820 DATA"

    def run(cmd, cwd):
        events.append(cmd[0])
        if cmd[0] == "hdplc++" and "-o" in cmd and cmd[cmd.index("-o") + 1] == "launcher.o":
            (cwd / "launcher.o").write_bytes(b"launcher")
        if cmd[0] == "hdplc++" and "-o" in cmd and cmd[cmd.index("-o") + 1] == "thunk.o":
            (cwd / "thunk.o").write_bytes(b"thunk")
        if cmd[0] == "llvm-ar":
            (cwd / "libthunk.a").write_bytes(b"ar")
        if cmd[0] == "hdpl-ld":
            (cwd / "kernel_entry.debug.elf").write_bytes(b"elf")
        if cmd[0] == "llvm-objcopy":
            (cwd / "kernel.bin").write_bytes(b"binary")

    def inspect(cmd, *, cwd, text):
        assert cmd == ["llvm-objdump", "-h", "kernel_entry.debug.elf"]
        assert (cwd / cmd[-1]).is_file() and text
        events.append(cmd[0])
        return sections

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.delenv("TIINY_KERNELS_LAUNCHER_CACHE", raising=False)
    monkeypatch.setattr(link.sdk, "run_tool", run)
    monkeypatch.setattr(link.subprocess, "check_output", inspect)
    with pytest.raises(ValueError, match="outside KERNEL"):
        link.link_bundle(tmp_path, tmp_path)
    assert events == ["hdplc++", "hdplc++", "llvm-ar", "hdpl-ld", "llvm-objdump"]
    assert not list(tmp_path.glob("*/checksums.json"))
    events.clear()
    sections = _ELF_SECTIONS
    # Precompiled launcher.o is already cached, so linking a new bundle skips compiling CppInclude.h.
    cold = link.link_bundle(tmp_path, tmp_path)
    hot = link.link_bundle(tmp_path, tmp_path)
    assert cold.bin_path == hot.bin_path and hot.link_ms == 0
    assert events == ["hdplc++", "llvm-ar", "hdpl-ld", "llvm-objdump", "llvm-objcopy"]
    # A second distinct bundle reuses the exact same cached launcher.o.
    events.clear()
    bundle2 = tmp_path / "bundle2"
    bundle2.mkdir()
    monkeypatch.setattr(
        link,
        "load_bundle",
        lambda _: SimpleNamespace(directory=bundle2, digest="fixture2", info=SimpleNamespace(symbol="probe2")),
    )
    second = link.link_bundle(bundle2, tmp_path)
    assert second.bin_path != cold.bin_path
    assert events == ["hdplc++", "llvm-ar", "hdpl-ld", "llvm-objdump", "llvm-objcopy"]
    # A separate work_dir reuses the global cached launcher.o without recompiling launcher.cpp.
    events.clear()
    other_work = tmp_path / "other_work"
    third = link.link_bundle(bundle2, other_work)
    assert third.bin_path != second.bin_path
    assert events == ["hdplc++", "llvm-ar", "hdpl-ld", "llvm-objdump", "llvm-objcopy"]


def test_gated_delta_decode_abi_and_craft_lut(tk):
    from tiiny_kernels.ops.experimental import GatedDeltaDecodeOp

    op = GatedDeltaDecodeOp()
    recipe = op.build()
    spec = op.spec()
    assert isinstance(spec, tk.KernelSpecV2) and recipe.spec == spec and recipe.rv0_safe
    q, k, v, gate, beta, state = spec.inputs
    assert q == k == v and q.shape == (1, 32, 1, 128)
    assert gate == beta and gate.strides == (0, 2, 64)
    assert state.shape == (1, 32, 128, 128) and spec.outputs == (state, q)
    # Golden FP16 payload from the native GDRRecurrentScan block, independent of the .npy header.
    payload = np.load(io.BytesIO(recipe.lut)).tobytes()
    assert hashlib.sha256(payload).hexdigest() == "136ab27396e035ea10425f7ddcd6187a9219aeea6a8f2119e7ce38a635069b41"
    assert len(payload) == spec.lut_header["total_size"]


@pytest.mark.parametrize("width", [1, 3, 4])
def test_dense_permuted_port_with_padding(tk, width):
    from tiiny_kernels.xh2.isim_abi import _pack_port, unpack_port

    # Craft stores one 32-head gate in the first column of a physical 4C32W tile.
    desc = tk.Port((1, 32, width), "4C32W", (1, 32, 4), strides=(0, 2, 64)).describe(0, "gate")
    values = np.arange(1, 32 * width + 1, dtype="f2").reshape(1, 32, width)
    raw = _pack_port(values, desc)
    physical = np.frombuffer(raw, dtype="f2").reshape(4, 32)
    np.testing.assert_array_equal(physical[:width], values[0].T)
    assert not physical[width:].any()
    np.testing.assert_array_equal(unpack_port(raw, desc), values)


@pytest.mark.parametrize("strides", [(0, 2, 32), (0, 2, 128), (0, -2, 64), (0, 0, 64)])
def test_simulator_rejects_non_dense_physical_slots(tk, strides):
    from tiiny_kernels.xh2.isim_abi import _pack_port, unpack_port

    desc = tk.Port((1, 32, 1), "4C32W", (1, 32, 4), strides=(0, 2, 64)).describe(0, "gate")
    desc["strides"] = strides
    with pytest.raises(NotImplementedError, match="Non-standard strides"):
        _pack_port(np.zeros((1, 32, 1), dtype="f2"), desc)
    with pytest.raises(NotImplementedError, match="Non-standard strides"):
        unpack_port(bytes(256), desc)


@pytest.mark.parametrize("weighted", [False, True])
def test_physical_slots_and_integrity(tk, tmp_path, weighted):
    from tiiny_kernels.xh2.bundle import load_bundle, write_manifest
    from tiiny_kernels.xh2.compiler import archive_metadata
    from tiiny_kernels.xh2.isim_abi import prepare_buffers

    x = tk.Port((1, 9, 128), "128C", (1, 1, 128))
    w = tk.Port((128,), "128C", (128,))
    ws = tk.Port((1, 9, 128), "NativeLayout", (1, 1, 1))
    if weighted:
        spec = tk.KernelSpecV2(name="test", inputs=(x,), outputs=(x, x), weights=(("scale", w),), workspaces=(ws,))
    else:
        spec = tk.KernelSpec("test", (x,), x)
    recipe = tk.Kernel.from_spec(spec, "void test() {}", rv0_safe=True)
    (tmp_path / "block.a").write_bytes(b"fixture")
    metadata = archive_metadata(recipe, "fixture")
    write_manifest(tmp_path, metadata)
    bundle = load_bundle(tmp_path)
    assert bundle.spec == spec and bundle.info.rv0_safe
    weights = {"scale": np.ones(w.shape, "f2")} if weighted else None
    data = (np.ones(x.shape, "f2"),)
    slots, outputs, lut = prepare_buffers(bundle, data, weights)
    assert len(slots) == spec.output_slot == bundle.info.input_count
    assert len(outputs) == len(spec.outputs)
    assert slots[-1] == bytes(512)
    if weighted:
        assert slots[1] == weights["scale"].tobytes()
        assert slots[2] == bytes(data[0].nbytes)
    assert lut is None
    with pytest.raises(ValueError, match="data inputs"):
        prepare_buffers(bundle, (), weights)
    # Unsupported outputs must be rejected before invoking the native runner.
    for invalid, reason in (({"dtype": {"decode": {}}}, "HMFP8"), ({"strides": [0]}, "Non-standard strides")):
        with pytest.MonkeyPatch.context() as patch:
            for key, value in invalid.items():
                patch.setitem(outputs[-1], key, value)
            with pytest.raises(NotImplementedError, match=reason):
                prepare_buffers(bundle, data, weights)
    (tmp_path / "block.a").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        load_bundle(tmp_path)
    metadata["model.json"]["Model"]["inputs"][-1]["mem_size"] = 128
    write_manifest(tmp_path, metadata)
    with pytest.raises(ValueError, match="Unexpected kernel ABI"):
        load_bundle(tmp_path)
    metadata["abi.json"]["version"] = 3
    write_manifest(tmp_path, metadata)
    with pytest.raises(ValueError, match="Unsupported XH2 kernel ABI"):
        load_bundle(tmp_path)


def test_options_and_capability_contract(tk, monkeypatch, tmp_path):
    from tiiny_kernels.xh2 import SimOptions, find_isim_lib, isim_runtime
    from tiiny_kernels.xh2.isim import _settings

    for args in ({"check_sm_hazard": 3}, {"timeout_ms": 0}, {"timeout_ms": -1}):
        with pytest.raises(ValueError):
            SimOptions(**args)
    with pytest.raises(ValueError, match="conflicts"):
        _settings(SimOptions(check_sm_hazard=2, extra_env={"ISIM_CHECK_SM_HAZARD": "0"}))
    monkeypatch.setenv("ISIM_LIB_PATH", str(tmp_path / "missing.so"))
    with pytest.raises(FileNotFoundError):
        find_isim_lib()
    monkeypatch.setattr(isim_runtime, "_load_isim_lib", lambda _: SimpleNamespace())
    monkeypatch.setenv("ISIM_XH2_RV0_ONLY", "0")
    monkeypatch.setenv("ISIM_CHECK_SM_HAZARD", "0")
    assert isim_runtime.open_runtime(tmp_path)[2] == ()
    monkeypatch.setenv("ISIM_CHECK_SM_HAZARD", "2")
    with pytest.raises(RuntimeError, match="check_sm_hazard"):
        isim_runtime.open_runtime(tmp_path)
    monkeypatch.setenv("ISIM_XH2_RV0_ONLY", "1")
    with pytest.raises(RuntimeError, match="rv0_only"):
        isim_runtime.open_runtime(tmp_path)


def test_simulator_reserves_isolated_trace_directories_for_concurrent_launches(tk, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from tiiny_kernels.xh2.isim import SimOptions, _settings

    options = SimOptions(trace_dir=tmp_path)
    with ThreadPoolExecutor(max_workers=4) as pool:
        launches = list(pool.map(_settings, [options] * 8))
    paths = {Path(env["ISIM_DUMP_AICORE"]) for env in launches}
    assert tmp_path in paths and len(paths) == len(launches)
    assert all((path / "device0").is_dir() for path in paths)
    existing = tmp_path / "old" / "device1" / "core_instr00.txt"
    existing.parent.mkdir(parents=True)
    existing.write_text("keep")
    new = Path(_settings(SimOptions(trace_dir=existing.parents[1]))["ISIM_DUMP_AICORE"])
    assert new.parent == existing.parents[1] and existing.read_text() == "keep"


def test_report_keeps_raw_failure_without_debug_tools(tk, tmp_path, monkeypatch):
    from tiiny_kernels.xh2 import SimResult, debug

    elf = tmp_path / "kernel.elf"
    elf.write_bytes(b"fixture")
    index = tmp_path / "debug_symbols.json"
    failure = "[HANG SNAPSHOT] pc=0x1000020 state=WAITING_SYNC(ind=123)"
    result = SimResult(
        (),
        124,
        0,
        0,
        0,
        "",
        failure,
        elf,
        debug_symbols_path=index,
        effective_options={"ISIM_CHECK_SM_HAZARD": "2"},
        failure_stage="execution",
    )

    def missing_tool(name):
        raise FileNotFoundError(name)

    monkeypatch.setattr(debug.sdk, "tool_path", missing_tool)
    for corrupt in (False, True):
        if corrupt:
            index.write_text("{")
        report = result.format_report()
        assert "stage=execution" in report and "ISIM_CHECK_SM_HAZARD=2" in report
        assert failure in report and "Symbols unavailable" in report


@pytest.mark.parametrize("stage", ["startup", "execution", "teardown"])
def test_worker_timeout_preserves_partial_diagnostics(tk, monkeypatch, tmp_path, stage):
    from tiiny_kernels.xh2 import isim_worker

    def timeout(cmd, **kwargs):
        if stage != "startup":
            metadata = {"pid": 1234, "version": "test"}
            if stage == "teardown":
                metadata["returncode"] = 0
            (Path(cmd[-1]) / "result.json").write_text(json.dumps(metadata))
        raise subprocess.TimeoutExpired("worker", 2, output=b"started", stderr=b"[HANG SNAPSHOT]")

    monkeypatch.setattr(subprocess, "run", timeout)
    result = isim_worker.isolated(tmp_path / "lib", {"ISIM_TIMEOUT": "1"}, tmp_path / "bin", [], [], None, 2)
    assert result.returncode == 124 and result.outputs == ()
    assert "HANG SNAPSHOT" in result.stderr and "started" in result.stdout
    assert result.failure_stage == stage and stage in result.stderr
    assert result.elapsed_ms == 0


def test_in_process_settings_are_applied_before_load_and_pinned(tk, monkeypatch, tmp_path):
    from tiiny_kernels.xh2 import isim_worker

    library = tmp_path / "lib.so"
    library.write_bytes(b"fixture")
    kernel = tmp_path / "kernel"
    kernel.write_bytes(b"kernel")
    monkeypatch.setenv("ISIM_CHECK_SM_HAZARD", "0")
    monkeypatch.setattr(isim_worker, "_native_config", None)
    monkeypatch.setattr(isim_worker, "_native_runtime", None)

    def load(path):
        assert path == library and os.environ["ISIM_CHECK_SM_HAZARD"] == "2"
        return object(), "test", ("check_sm_hazard",)

    monkeypatch.setattr(isim_worker, "open_runtime", load)
    monkeypatch.setattr(isim_worker, "execute", lambda *a, **kw: (17, [], 0, 1.0, 0))

    def run(mode):
        return isim_worker.in_process(library, {"ISIM_CHECK_SM_HAZARD": mode}, kernel, [], [], None, 2)

    assert run("2").returncode == 17 and os.environ["ISIM_CHECK_SM_HAZARD"] == "0"
    with pytest.raises(ValueError, match="pinned"):
        run("1")
    library.write_bytes(b"new version")
    with pytest.raises(ValueError, match="pinned"):
        run("2")


@pytest.mark.parametrize("submit,join", [(0, 0), (0, 9), (17, 0)])
def test_hal_join_precedes_readback_and_release(tk, submit, join):
    from tiiny_kernels.xh2 import isim_runtime

    events = []

    def operation(name, result=0):
        def call(*args):
            events.append(name)
            return result

        return call

    lib = SimpleNamespace(
        sim_set_core_version=operation("version", True),
        sim_hm_ipu_create=operation("create"),
        sim_hm_ipu_init=operation("init"),
        sim_hm_ipu_device_params=operation("params"),
        sim_hm_ipu_mem_alloc=operation("alloc"),
        sim_hm_ipu_mem_write=operation("write"),
        sim_hm_ipu_submit=operation("submit", submit),
        sim_hm_ipu_join=operation("join", join),
        sim_hm_ipu_mem_read=operation("read"),
        sim_hm_ipu_mem_free=operation("free"),
        sim_hm_ipu_destroy=operation("destroy"),
    )
    code, outputs, *_ = isim_runtime.execute(
        lib, b"binary", [b"x", bytes(512)], [2], None, ncore=1, readback_inputs=(0,)
    )
    assert code == (submit or join)
    assert events.count("free") == events.count("alloc") and events[-1] == "destroy"
    assert ("join" in events) == (submit == 0)
    if not submit:
        assert events.index("submit") < events.index("join") < events.index("free")
    if code:
        assert not outputs and "read" not in events
    else:
        assert outputs == [bytes(2), bytes(1)]
        assert events.index("join") < events.index("read") < events.index("free")


def test_symbol_ranges_preserve_templates_and_ignore_local_labels(tk, tmp_path, monkeypatch):
    from tiiny_kernels.xh2 import debug

    elf = tmp_path / "kernel.elf"
    header = tmp_path / "example.h"
    header.write_text("line 1\n  compute();\n")
    elf.write_bytes(b"fixture")
    dump = f"""SYMBOL TABLE:
00040000 g     F KERNEL 00000004 _start
00040004 l     F KERNEL 00000010 .hidden ns::Op<Param<4>>::run(float)
00040008 l       KERNEL 00000000 .Lpcrel_hi0
Disassembly of section KERNEL:
00040000 <_start>:
   40000: nop
00040004 <ns::Op<Param<4>>::run(float)>:
; {header}:2
   40004: addi sp, sp, -16
00040008 <.Lpcrel_hi0>:
   40008: nop
"""
    monkeypatch.setattr(debug.sdk, "tool_path", lambda tool: tool)
    monkeypatch.setattr(subprocess, "check_output", lambda *args, **kwargs: dump)
    index = tmp_path / "debug_symbols.json"
    symbols = debug.build_debug_symbols(elf, index)
    assert (index.parent / json.loads(index.read_text())["elf"]).samefile(elf)
    header.write_text("line 1\n  changed_since_build();\n")
    symbols = debug.build_debug_symbols(elf, index)
    base = 0x1000000000
    resolved = debug.symbolize_pc(symbols, base + 8, base)
    assert resolved.function == "ns::Op<Param<4>>::run(float)"
    assert resolved.file == str(header) and resolved.line == 2 and resolved.source_line == "compute();"
    assert debug.symbolize_pc(symbols, base + 0x14, base) is None
    assert debug.symbolize_pc(symbols, base - 4, base) is None
    assert debug.annotate_diagnostics("pc=0x1000000020", symbols, base) == "pc=0x1000000020"


def test_bounded_macro_trace_keeps_global_totals_and_pc_counts(tk, tmp_path):
    root = tmp_path / "device0"
    root.mkdir()
    (root / "core_instr00.txt").write_text(
        """[proc:0][LOAD](1'th)[pc=0x104][dev=0]
GM->SM
src_d1 : 64 , 1B
src_d2 : 2
src_d3 : 3
tile_copy : 0xf
*****
[proc:0][DMA_SM2SM](2'th)[pc=0x108][dev=0]
d1 : 6 , out
d2 : 2 , out
d3 : 3 , out
d1 : 12 , in
d2 : 3 , in
d3 : 1 , in
*****
[proc:1][SYNC](3'th)[pc=0x110][dev=0]
sync_indicator : 0x10
*****"""
    )
    (root / "core_instr01.txt").write_text(
        """[proc:4][DMA_STORE]
dst_d0 : 0x40
dst_d1 : 2
dst_d2 : 4
*****
[proc:4][DMA_TRANSPOSE]
out_d1 : 2
out_d2 : 4
out_d3 : 8
*****
[proc:4][DMA_SM2WB]
d1 : 3
d2 : 4
d3 : 5
*****
[proc:5][SYNC](4'th)[pc=0x110][dev=0]
indicator : 0x1"""
    )
    full = tk.xh2.parse_macro_trace(tmp_path)
    assert full.pc_counts == {0x104: 1, 0x108: 1, 0x110: 2}
    assert full.tile_events[0][-1].indicator == 16
    assert full.macro_counts["SYNC"] == 2
    assert full.payload_bytes == {
        "LOAD": 384,
        "DMA_STORE": 512,
        "DMA_TRANSPOSE": 1024,
        "DMA_SM2WB": 960,
        "DMA_SM2SM": 576,
    }
    result = tk.xh2.SimResult((), 0, 1, 1, 1, "", "", tmp_path / "missing.elf", trace_dir=tmp_path)
    text, report = result._diagnostics(max_trace_events=0)
    assert report.macro_counts == full.macro_counts and report.payload_bytes == full.payload_bytes
    assert not any(report.tile_events.values())
    assert full.format_summary(max_events_per_tile=0) in text
    for limit in (0, 1):
        trace = tk.xh2.parse_macro_trace(tmp_path, max_events_per_tile=limit)
        assert trace.tile_events == {tile: events[:limit] for tile, events in full.tile_events.items()}
        assert trace.macro_counts == full.macro_counts
        assert trace.payload_bytes == full.payload_bytes
        assert trace.pc_counts == full.pc_counts
        assert trace.format_summary(max_events_per_tile=limit) == full.format_summary(max_events_per_tile=limit)
        with pytest.raises(ValueError, match="complete event stream"):
            trace.find_execution(SimpleNamespace(events=()), tile=1)
    with pytest.raises(ValueError, match="nonnegative"):
        tk.xh2.parse_macro_trace(tmp_path, max_events_per_tile=-1)


@pytest.mark.parametrize("invalid", ["", "0", "unknown"])
def test_incomplete_transfer_invalidates_payload_total(tk, tmp_path, invalid):
    device = tmp_path / "device0"
    device.mkdir()
    load = "[proc:0][LOAD]\nsrc_d1: {width}\nsrc_d2: 1\nsrc_d3: 1\n*****\n"
    (device / "core_instr00.txt").write_text("".join(load.format(width=value) for value in (64, invalid, 128)))
    report = tk.xh2.parse_macro_trace(tmp_path, max_events_per_tile=0)
    assert report.macro_counts == {"LOAD": 3}
    assert report.payload_bytes == {"LOAD": None}
    assert "LOAD=unknown" in report.format_summary()


@pytest.mark.parametrize("axis", [2, 3])
def test_g32e8_ports_preserve_raw_bytes_and_validate_packing(tk, axis):
    from tiiny_kernels.xh2.isim_abi import _pack_port, unpack_port

    shape = (1, 2, 64, 256)
    desc = tk.Port(shape, "256C", (1, 1, 1, 256), dtype="int8", axis=axis).describe(0, "cache")
    image = np.arange(np.prod(shape)).astype("int8").reshape(shape)[..., ::-1]
    raw = _pack_port(image, desc)
    assert raw == image.tobytes()
    restored = unpack_port(raw, desc)
    assert restored.dtype == np.int8 and restored.tobytes() == image.tobytes()
    with pytest.raises(ValueError, match="dtype"):
        _pack_port(image.astype(np.float16), desc)
    for invalid in ({"axis": False}, {"axis": 1}, {"axis": 4}, {"format": "unknown"}):
        desc["dtype"]["decode"] = {"format": "g32e8", "axis": axis, **invalid}
        with pytest.raises(NotImplementedError, match="HMFP8"):
            unpack_port(raw, desc)


@pytest.mark.parametrize("invalid", [(0, 0), (-1,), (False,), (1,), (2,)])
def test_readback_rejects_duplicate_or_non_data_ports_before_launch(tk, invalid):
    from tiiny_kernels.xh2.isim import SimOptions, run_linked

    # One data port. Later slots can contain weights, workspace, or SDK scratch.
    linked = SimpleNamespace(bundle=SimpleNamespace(spec=SimpleNamespace(inputs=(0,))))
    with pytest.raises(ValueError, match="distinct data input"):
        run_linked(linked, (), weights=None, options=SimOptions(), readback_inputs=invalid)


def test_find_isim_lib_honors_isim_path(tk, monkeypatch, tmp_path):
    import sys

    from tiiny_kernels.xh2 import isim

    lib_dir = tmp_path / "lib"
    lib_dir.mkdir()
    lib_file = lib_dir / "libriscv.so"
    lib_file.write_bytes(b"fake")
    monkeypatch.delenv("ISIM_LIB_PATH", raising=False)
    monkeypatch.delenv("ISIM_HOME", raising=False)
    monkeypatch.setenv("ISIM_PATH", str(tmp_path))
    monkeypatch.setitem(sys.modules, "xh2_sim", None)
    monkeypatch.setattr(isim, "__file__", str(tmp_path / "site-packages" / "tiiny_kernels" / "xh2" / "isim.py"))
    assert isim.find_isim_lib() == lib_file.resolve()


def test_find_isim_lib_prefers_xh2sim_over_isim(tk, monkeypatch, tmp_path):
    import sys

    from tiiny_kernels.xh2 import isim

    ws = tmp_path / "ws"
    xh2_lib = ws / "xh2-sim" / "build" / "release" / "libxh2sim.so"
    xh2_lib.parent.mkdir(parents=True)
    xh2_lib.write_bytes(b"xh2")
    isim_lib = ws / "isim" / "output" / "lib" / "libriscv.so"
    isim_lib.parent.mkdir(parents=True)
    isim_lib.write_bytes(b"isim")
    fake_isim = ws / "tiinyexport" / "tiiny-kernels" / "tiiny_kernels" / "xh2" / "isim.py"
    monkeypatch.delenv("ISIM_LIB_PATH", raising=False)
    monkeypatch.delenv("ISIM_HOME", raising=False)
    monkeypatch.setitem(sys.modules, "xh2_sim", None)
    monkeypatch.setattr(isim, "__file__", str(fake_isim))
    assert isim.find_isim_lib() == xh2_lib.resolve()

    home_dir = tmp_path / "sdk"
    home_xh2 = home_dir / "lib" / "libxh2sim.so"
    home_xh2.parent.mkdir(parents=True)
    home_xh2.write_bytes(b"home-xh2")
    (home_dir / "lib" / "libriscv.so").write_bytes(b"home-rv")
    monkeypatch.setenv("ISIM_HOME", str(home_dir))
    assert isim.find_isim_lib() == home_xh2.resolve()


def test_find_isim_lib_supports_macos_dylib(tk, monkeypatch, tmp_path):
    import sys

    from tiiny_kernels.xh2 import isim

    ws = tmp_path / "ws"
    dylib = ws / "xh2-sim" / "build" / "release" / "libxh2sim.dylib"
    dylib.parent.mkdir(parents=True)
    dylib.write_bytes(b"mach-o")
    fake_isim = ws / "tiinyexport" / "tiiny-kernels" / "tiiny_kernels" / "xh2" / "isim.py"
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.delenv("ISIM_LIB_PATH", raising=False)
    monkeypatch.delenv("ISIM_HOME", raising=False)
    monkeypatch.setitem(sys.modules, "xh2_sim", None)
    monkeypatch.setattr(isim, "__file__", str(fake_isim))
    assert isim.find_isim_lib() == dylib.resolve()

    home_dir = tmp_path / "sdk"
    home_dylib = home_dir / "lib" / "libxh2sim.dylib"
    home_dylib.parent.mkdir(parents=True)
    home_dylib.write_bytes(b"home-mach-o")
    monkeypatch.setenv("ISIM_HOME", str(home_dir))
    assert isim.find_isim_lib() == home_dylib.resolve()


def test_find_macro_log_tool_discovers_xh2sim_build_and_wheel(tk, monkeypatch, tmp_path):
    import sys
    import types

    from tiiny_kernels.xh2 import debug, isim

    build_dir = tmp_path / "xh2-sim" / "build" / "release"
    build_dir.mkdir(parents=True)
    fake_lib = build_dir / "libxh2sim.so"
    fake_lib.write_bytes(b"so")
    sibling_tool = build_dir / "macro_log_tool"
    sibling_tool.write_text("#!/bin/sh\nexit 0\n")
    sibling_tool.chmod(0o755)
    monkeypatch.delenv("ISIM_HOME", raising=False)
    monkeypatch.setattr(isim, "find_isim_lib", lambda path=None: fake_lib)
    monkeypatch.setitem(sys.modules, "xh2_sim", None)
    assert debug.find_macro_log_tool() == sibling_tool

    # Wheel fallback via xh2_sim.macro_log_tool_path() when find_isim_lib() fails
    wheel_tool = tmp_path / "wheel" / "xh2_sim" / "bin" / "macro_log_tool"
    wheel_tool.parent.mkdir(parents=True)
    wheel_tool.write_text("#!/bin/sh\nexit 0\n")
    wheel_tool.chmod(0o755)
    fake_pkg = types.SimpleNamespace(macro_log_tool_path=lambda: wheel_tool)
    monkeypatch.setattr(isim, "find_isim_lib", lambda path=None: (_ for _ in ()).throw(FileNotFoundError("none")))
    monkeypatch.setitem(sys.modules, "xh2_sim", fake_pkg)
    monkeypatch.setattr(debug.shutil, "which", lambda name: None)
    assert debug.find_macro_log_tool() == wheel_tool.resolve()


def test_dynamic_config_struct_and_runtime_dispatch(tk):
    import ctypes

    from tiiny_kernels.xh2 import isim_runtime

    assert ctypes.sizeof(isim_runtime._Xh2SimConfig) == 56
    assert ctypes.sizeof(isim_runtime._Xh2SimRunResult) == 296
    assert ctypes.sizeof(isim_runtime._Xh2SimPipeStat) == 72
    assert ctypes.sizeof(isim_runtime._Xh2SimDiagEvent) == 208
    seen = {}

    def fake_run_launch(handle, launch_ptr, cfg_ptr, res_ptr):
        seen["cfg"] = cfg_ptr._obj
        res_ptr._obj.returncode = 0
        res_ptr._obj.latency_cycles = 2345
        return 0

    lib = SimpleNamespace(
        sim_set_core_version=lambda *a: True,
        sim_hm_ipu_create=lambda *a: 0,
        sim_hm_ipu_init=lambda *a: 0,
        sim_hm_ipu_device_params=lambda *a: 0,
        sim_hm_ipu_mem_alloc=lambda *a: 0,
        sim_hm_ipu_mem_write=lambda *a: 0,
        sim_hm_ipu_submit=lambda *a: (_ for _ in ()).throw(AssertionError("should use xh2_sim_run_launch")),
        sim_hm_ipu_join=lambda *a: 0,
        sim_hm_ipu_mem_read=lambda *a: 0,
        sim_hm_ipu_mem_free=lambda *a: 0,
        sim_hm_ipu_destroy=lambda *a: 0,
        xh2_sim_run_launch=fake_run_launch,
    )
    rt = isim_runtime.DeviceRuntime(lib)
    try:
        cfg = {
            "thread_config": 0x2000,
            "profiling": 1,
            "check_done": 0,
            "error_repeat_done": 0,
            "show_done_left": 0,
            "check_lane": 0,
            "rv0_only": 0,
            "check_sm_hazard": -1,
            "show_launch": 1,
            "timeout_ms": 5000,
            "sm_poison": -1,
            "reserved": 0,
        }
        code, _outs, latency, _ms, _base = rt.run(
            b"bin", [("data", b"x"), ("zero", 512)], [2], None, ncore=1, run_config=cfg
        )
    finally:
        rt.close()
    assert code == 0 and latency == 2345
    assert seen["cfg"].struct_size == 56
    assert seen["cfg"].profiling == 1 and seen["cfg"].check_sm_hazard == -1 and seen["cfg"].timeout_ms == 5000
    assert seen["cfg"].sm_poison == -1 and seen["cfg"].reserved == 0


def test_sm_poison_option_validation_and_settings(tk, monkeypatch, tmp_path):
    from tiiny_kernels.xh2 import SimOptions, isim_runtime
    from tiiny_kernels.xh2.isim import _settings

    assert "ISIM_SM_POISON" not in _settings(SimOptions())
    for val in (0, 0xCD, 255):
        assert SimOptions(sm_poison=val).sm_poison == val
        assert _settings(SimOptions(sm_poison=val))["ISIM_SM_POISON"] == str(val)
    for invalid in (-1, -2, 256, True, False, "0xcd"):
        with pytest.raises(ValueError, match="sm_poison"):
            SimOptions(sm_poison=invalid)
    monkeypatch.setattr(isim_runtime, "_load_isim_lib", lambda _: SimpleNamespace())
    monkeypatch.setenv("ISIM_XH2_RV0_ONLY", "0")
    monkeypatch.setenv("ISIM_CHECK_SM_HAZARD", "0")
    monkeypatch.setenv("ISIM_SM_POISON", str(0xCD))
    with pytest.raises(RuntimeError, match="sm_poison"):
        isim_runtime.open_runtime(tmp_path)


def test_protect_readonly_gm_option_and_capability(tk, monkeypatch, tmp_path):
    from tiiny_kernels.xh2 import SimOptions, isim_runtime
    from tiiny_kernels.xh2.isim import _settings

    assert "ISIM_PROTECT_RO_GM" not in _settings(SimOptions())
    assert _settings(SimOptions(protect_readonly_gm=True))["ISIM_PROTECT_RO_GM"] == "1"
    for invalid in (1, 0, "true", None):
        with pytest.raises(ValueError, match="protect_readonly_gm"):
            SimOptions(protect_readonly_gm=invalid)
    monkeypatch.setattr(isim_runtime, "_load_isim_lib", lambda _: SimpleNamespace())
    monkeypatch.setenv("ISIM_XH2_RV0_ONLY", "0")
    monkeypatch.setenv("ISIM_CHECK_SM_HAZARD", "0")
    monkeypatch.setenv("ISIM_SM_POISON", "-1")
    monkeypatch.setenv("ISIM_PROTECT_RO_GM", "1")
    with pytest.raises(RuntimeError, match="ro_gm_guard"):
        isim_runtime.open_runtime(tmp_path)


def test_device_buffer_validation_and_layout_checks(tk, tmp_path):
    from tiiny_kernels.xh2 import SimOptions, SimSession, isim_runtime
    from tiiny_kernels.xh2.isim import run_linked
    from tiiny_kernels.xh2.isim_abi import validate_device_buffer

    linked = SimpleNamespace(bundle=SimpleNamespace(spec=SimpleNamespace(inputs=(0,), writable_inputs=())))
    with pytest.raises(ValueError, match="requires a SimSession"):
        run_linked(linked, (), weights=None, options=SimOptions(), keep_outputs=True)
    with SimSession() as session:
        with pytest.raises(ValueError, match="trace_dir or trace_log"):
            run_linked(
                linked, (), weights=None, options=SimOptions(trace_dir=tmp_path), session=session, keep_outputs=True
            )

    a = tk.Port((1, 16, 128), "128C", (1, 1, 128)).describe(0, "out")
    b = tk.Port((1, 16, 128), "128C", (1, 1, 128)).describe(0, "in")
    validate_device_buffer(a, b)
    for bad in (
        tk.Port((1, 8, 128), "128C", (1, 1, 128)).describe(0, "bad_shape"),
        tk.Port((1, 16, 128), "128C", (1, 1, 128), dtype="float32").describe(0, "bad_dtype"),
        tk.Port((1, 16, 128), "4C32W", (1, 1, 4), strides=(0, 2, 32)).describe(0, "bad_strides"),
    ):
        with pytest.raises(ValueError):
            validate_device_buffer(bad, b)
    bad_size = {**a, "mem_size": int(a["mem_size"]) + 64}
    with pytest.raises(ValueError, match="mem_size"):
        validate_device_buffer(bad_size, b)

    events = []
    next_addr = [0x100000]

    def alloc(h, size, addr_ptr, mt):
        events.append("alloc")
        addr_ptr._obj.value = next_addr[0]
        next_addr[0] += size + 0x100
        return 0

    lib = SimpleNamespace(
        sim_set_core_version=lambda *a: True,
        sim_hm_ipu_create=lambda *a: 0,
        sim_hm_ipu_init=lambda *a: 0,
        sim_hm_ipu_device_params=lambda *a: 0,
        sim_hm_ipu_mem_alloc=alloc,
        sim_hm_ipu_mem_write=lambda *a: (events.append("write"), 0)[1],
        sim_hm_ipu_submit=lambda *a: (events.append("submit"), 0)[1],
        sim_hm_ipu_join=lambda *a: (events.append("join"), 0)[1],
        sim_hm_ipu_mem_read=lambda *a: (events.append("read"), 0)[1],
        sim_hm_ipu_mem_free=lambda *a: (events.append("free"), 0)[1],
        sim_hm_ipu_destroy=lambda *a: (events.append("destroy"), 0)[1],
    )
    rt = isim_runtime.DeviceRuntime(lib)
    try:
        ret, outs, *_ = rt.run(b"bin", [("zero", 512)], [8], None, ncore=1, keep_outputs=True)
        assert ret == 0 and outs == [] and len(rt.last_output_handles) == 1
        h1 = rt.last_output_handles[0]
        writes_before = events.count("write")
        allocs_before = events.count("alloc")
        ret2, outs2, *_ = rt.run(b"bin", [("handle", h1, 8), ("zero", 512)], [8], None, ncore=1, keep_outputs=True)
        assert ret2 == 0 and outs2 == [] and len(rt.last_output_handles) == 1
        # Second launch reuses h1 without uploading it; only kernel, scratch, out, var_table, param_block are written.
        assert events.count("write") - writes_before == writes_before
        assert events.count("alloc") - allocs_before == allocs_before
        buf = bytearray(8)
        rt.read_buffer_into(h1, buf)
        assert events.count("read") == 1
        assert rt.free_buffer(h1) is True
        assert rt.free_buffer(h1) is False
    finally:
        rt.close()
    assert events.count("free") == events.count("alloc") and events[-1] == "destroy"


def test_auto_sm_hazard_resolution(tk, monkeypatch, tmp_path):
    from tiiny_kernels.xh2 import SimOptions, isim_runtime
    from tiiny_kernels.xh2.isim import _settings

    assert _settings(SimOptions(check_sm_hazard="auto"))["ISIM_CHECK_SM_HAZARD"] == "auto"
    for invalid in ("warn", True, False, 3, -1):
        with pytest.raises(ValueError):
            SimOptions(check_sm_hazard=invalid)

    monkeypatch.setattr(isim_runtime, "_load_isim_lib", lambda _: SimpleNamespace())
    monkeypatch.setenv("ISIM_XH2_RV0_ONLY", "0")
    monkeypatch.setenv("ISIM_CHECK_SM_HAZARD", "auto")
    isim_runtime.open_runtime(tmp_path)
    assert os.environ["ISIM_CHECK_SM_HAZARD"] == "0"

    monkeypatch.setattr(
        isim_runtime,
        "_load_isim_lib",
        lambda _: SimpleNamespace(sim_hm_ipu_xh2_capabilities=lambda: 2),
    )
    monkeypatch.setenv("ISIM_CHECK_SM_HAZARD", "auto")
    isim_runtime.open_runtime(tmp_path)
    assert os.environ["ISIM_CHECK_SM_HAZARD"] == "2"


def test_prepare_launch_buffers_zero_copy_and_int_workspaces(tk, tmp_path):
    from tiiny_kernels.xh2.bundle import load_bundle, write_manifest
    from tiiny_kernels.xh2.compiler import archive_metadata
    from tiiny_kernels.xh2.isim_abi import prepare_launch_buffers

    x = tk.Port((1, 9, 128), "128C", (1, 1, 128))
    w = tk.Port((128,), "128C", (128,))
    ws = tk.Port((1, 9, 128), "NativeLayout", (1, 1, 1))
    spec = tk.KernelSpecV2(name="ws_test", inputs=(x,), outputs=(x,), weights=(("scale", w),), workspaces=(ws,))
    recipe = tk.Kernel.from_spec(spec, "void ws_test() {}", rv0_safe=True)
    (tmp_path / "block.a").write_bytes(b"fixture")
    write_manifest(tmp_path, archive_metadata(recipe, "fixture"))
    bundle = load_bundle(tmp_path)
    data = (np.ones(x.shape, "f2"),)
    scale = np.full(w.shape, 3, "f2")
    views, outputs, lut, weight_indices = prepare_launch_buffers(bundle, data, {"scale": scale})
    assert isinstance(views[0], memoryview) and views[0].nbytes == data[0].nbytes
    assert isinstance(views[1], memoryview) and views[1].nbytes == scale.nbytes
    assert weight_indices == (1,)
    assert all(isinstance(v, int) for v in views[2:])
    assert views[2] == data[0].nbytes and views[3] == 512
    assert len(outputs) == 1 and lut is None


def test_xh2_latency_cycles_uses_core_end_cyc_delta(tk):
    from tiiny_kernels.xh2 import isim_runtime

    ticks = iter([1000, 5173])
    lib = SimpleNamespace(
        sim_set_core_version=lambda *a: True,
        sim_hm_ipu_create=lambda *a: 0,
        sim_hm_ipu_init=lambda *a: 0,
        sim_hm_ipu_device_params=lambda *a: 0,
        sim_hm_ipu_mem_alloc=lambda *a: 0,
        sim_hm_ipu_mem_write=lambda *a: 0,
        sim_hm_ipu_submit=lambda *a: 0,
        sim_hm_ipu_join=lambda *a: 0,
        sim_hm_ipu_mem_read=lambda *a: 0,
        sim_hm_ipu_mem_free=lambda *a: 0,
        sim_hm_ipu_destroy=lambda *a: 0,
        sim_get_last_kernel_latency=lambda: 0,
        sim_get_core_end_cyc=lambda: next(ticks),
    )
    code, _outputs, latency, _ms, _base = isim_runtime.execute(lib, b"bin", [b"x", 512], [2], None, ncore=1)
    assert code == 0 and latency == 4173


def test_perf_trace_abi_v4_struct_and_decoding(tk):
    import struct

    from tiiny_kernels.xh2 import SimOptions, SimResult, SimTraceEvent, isim_runtime
    from tiiny_kernels.xh2.isim import _settings

    assert isim_runtime._CAPABILITIES[256] == "perf_trace"
    assert struct.calcsize("<HHHHQQQI28s") == 64

    raw = b"".join(
        [
            struct.pack("<HHHHQQQI28s", 0, 0, 0, 0, 10, 20, 120, 4096, b"LOAD"),
            struct.pack("<HHHHQQQI28s", 0, 0, 7, 1, 50, 120, 520, 16, b"TE_W8"),
        ]
    )
    decoded = isim_runtime.decode_trace_events(raw, {0: "load0", 7: "te"})
    assert len(decoded) == 2
    assert decoded[0]["engine"] == "load0"
    assert decoded[0]["subname"] == "LOAD"
    assert decoded[1]["engine"] == "te"
    assert decoded[1]["flags"] == 1

    opts = SimOptions(collect_trace=True)
    env = _settings(opts)
    assert env["ISIM_PROFILING"] == "1"

    result = SimResult(
        outputs=(),
        returncode=0,
        elapsed_ms=1.0,
        link_ms=0.0,
        latency_cycles=500,
        stdout="",
        stderr="",
        debug_elf=Path("/tmp/none.elf"),
        trace_events=tuple(SimTraceEvent(**item) for item in decoded),
        ncore=2,
    )
    parsed = result.to_macro_trace(freq_hz=1e9)
    assert parsed["source"] == "sim"
    assert parsed["tiles"][0]["engines"]["te"]["busy_cycles"] == 400


def test_sim_session_repeated_launch_perf_trace_resets_cleanly(tk, tmp_path):
    from tiiny_kernels.ops.gather import GatherRowsOp
    from tiiny_kernels.xh2 import SimOptions, SimSession, find_isim_lib, simulate

    try:
        find_isim_lib()
    except FileNotFoundError:
        pytest.skip("xh2-sim library not available")
    try:
        from tiiny_kernels.xh2.compiler import hdpl_toolchain_fingerprint

        hdpl_toolchain_fingerprint()
    except (ImportError, FileNotFoundError, RuntimeError) as exc:
        pytest.skip(f"HDPL toolchain unavailable: {exc}")

    rng = np.random.default_rng(42)
    op = GatherRowsOp(table_rows=256, out_rows=64, width=256)
    inputs = [
        rng.standard_normal((256, 256)).astype(np.float16),
        rng.integers(0, 256, size=(64,), dtype=np.int32),
    ]
    with SimSession() as sess:
        lats = []
        ref_out = None
        for _ in range(3):
            r = simulate(
                op,
                inputs,
                cache=tmp_path / "cache",
                session=sess,
                options=SimOptions(profiling=True, collect_trace=True),
            )
            assert r.returncode == 0
            assert "perf_trace" in r.capabilities
            assert r.trace_events
            assert all(e.engine != "other" for e in r.trace_events)
            last_end = max(e.end_cycle for e in r.trace_events)
            assert r.latency_cycles >= last_end
            assert r.latency_cycles > 0
            lats.append(r.latency_cycles)
            if ref_out is None:
                ref_out = r.outputs[0]
            else:
                assert np.array_equal(r.outputs[0], ref_out)
        # Ensure launches are independent (no accumulation across repeated launches)
        assert max(lats) < 2 * min(lats)
