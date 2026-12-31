"""Tests for zero-invasive XH2 hardware MacroTrace wrapping, parsing, and Perfetto export."""

from __future__ import annotations

import gzip
import json
import struct
from pathlib import Path

import pytest

from tiiny_kernels.ops.gather import GatherRowsOp
from tiiny_kernels.ops.qkv import PackedQKVOp
from tiiny_kernels.xh2 import (
    compare_macro_traces,
    export_perfetto_trace,
    format_macro_trace_summary,
    format_trace_comparison,
    parse_hw_macro_trace,
    parse_macro_trace,
    sim_trace_to_macro_trace,
    wrap_hw_macro_trace,
)
from tiiny_kernels.xh2.compiler import hdpl_toolchain_fingerprint


_END_TAG = 0x616365456E64


def _pkt(op_code: int, op_cnt: int, ts: int, op_type: int, *, lose_cnt: int = 0, lose_type: int = 0, looped: int = 0):
    word = (
        (ts & 0xFFFFFFFF)
        | ((op_cnt & 0x3FF) << 32)
        | ((op_code & 0x1F) << 42)
        | ((op_type & 0x1) << 47)
        | ((lose_type & 0x3) << 48)
        | ((lose_cnt & 0x7F) << 50)
        | ((looped & 0x1) << 59)
    )
    return struct.pack("<Q", word)


def _require_hdpl() -> None:
    try:
        hdpl_toolchain_fingerprint()
    except (ImportError, FileNotFoundError, RuntimeError) as exc:
        pytest.skip(f"HDPL toolchain unavailable: {exc}")


def test_wrap_preserves_existing_debug_parse_macro_trace() -> None:
    from tiiny_kernels.xh2 import debug

    assert parse_macro_trace is debug.parse_macro_trace


def test_wrap_hw_macro_trace_v1_and_v2_slots_and_hdpl(tmp_path: Path) -> None:
    v1_op = GatherRowsOp(table_rows=64, out_rows=64, width=128)
    v1_wrapped = wrap_hw_macro_trace(v1_op, bytes_per_tile=8192, hart_map=0x11111111)
    assert len(v1_wrapped.spec.inputs) == len(v1_op.spec().inputs)
    assert len(v1_wrapped.spec.outputs) == 2
    assert v1_wrapped.spec.outputs[-1].shape == (v1_op.spec().ncore * 4, 8192 // 4)
    assert v1_wrapped.spec.outputs[-1].dtype == "int32"
    inner_v1 = [u for u in v1_wrapped.translation_units if not u.is_entry]
    wrapper_v1 = [u for u in v1_wrapped.translation_units if u.is_entry]
    assert len(wrapper_v1) == 1
    assert dict(inner_v1[0].defines)["TIINY_ENTRY"] == "__tk_macro_trace_inner"
    assert dict(inner_v1[0].defines)["TIINY_OUTPUT_SLOT"] == str(v1_op.spec().output_slot)
    assert dict(wrapper_v1[0].defines)["TK_MACRO_TRACE_SLOT"] == str(v1_op.spec().output_slot + 1)

    v2_op = PackedQKVOp(capacity=2048)
    v2_wrapped = wrap_hw_macro_trace(v2_op, bytes_per_tile=4096, hart_map=0x10001)
    assert v2_wrapped.spec.inputs == v2_op.spec().inputs
    assert v2_wrapped.spec.weights == v2_op.spec().weights
    assert v2_wrapped.spec.workspaces == v2_op.spec().workspaces
    assert v2_wrapped.spec.outputs[:-1] == v2_op.spec().outputs
    assert v2_wrapped.spec.outputs[-1].shape == (v2_op.spec().ncore * 4, 4096 // 4)
    inner_v2 = [u for u in v2_wrapped.translation_units if not u.is_entry]
    wrapper_v2 = [u for u in v2_wrapped.translation_units if u.is_entry]
    assert dict(inner_v2[0].defines)["TIINY_ENTRY"] == "__tk_macro_trace_inner"
    assert dict(inner_v2[0].defines)["TIINY_NUM_OUTPUTS"] == str(len(v2_op.spec().outputs))
    assert dict(wrapper_v2[0].defines)["TK_MACRO_TRACE_SLOT"] == str(
        v2_op.spec().output_slot + len(v2_op.spec().outputs)
    )
    assert inner_v2[0].generated_headers

    with pytest.raises(ValueError, match="bytes_per_tile"):
        wrap_hw_macro_trace(v1_op, bytes_per_tile=1024)
    with pytest.raises(ValueError, match="hart_map"):
        wrap_hw_macro_trace(v1_op, hart_map=1 << 32)

    _require_hdpl()
    v1_wrapped.compile(tmp_path / "v1", strict_odr=True)
    v2_wrapped.compile(tmp_path / "v2", strict_odr=True)


def test_parse_export_and_summary_synthetic_packets(tmp_path: Path) -> None:
    # Tile 0 timeline (1 GHz -> 1 cycle = 1 ns):
    #   load1      [100, 200)
    #   dma_0      [150, 300)  (overlaps load1)
    #   te         [250, 450)  (overlaps dma_0: [250, 300))
    #   gap 1:     [450, 550)  (100 cyc, te -> vec512_vp0)
    #   vec512_vp0 [550, 650)
    #   nl         [650, 700)
    #   gap 2:     [700, 900)  (200 cyc, nl -> store)
    #   store      [900, 1000)
    # Total span: [100, 1000) = 900 cyc
    #   compute union: [250,450) U [550,650) U [650,700) = 200 + 150 = 350 cyc
    #   dma union:     [100,300) U [900,1000) = 300 cyc
    #   active union:  [100,450) U [550,700) U [900,1000) = 350 + 150 + 100 = 600 cyc
    #   overlap:       350 + 300 - 600 = 50 cyc
    #   idle bubble:   900 - 600 = 300 cyc
    tile0 = b"".join(
        [
            _pkt(0b00001, 1, 100, 0),  # load1 GO
            _pkt(0b01010, 1, 150, 0),  # dma_0 GO
            _pkt(0b00001, 1, 200, 1),  # load1 DONE
            _pkt(0b00010, 1, 250, 0),  # te GO
            _pkt(0b01010, 1, 300, 1),  # dma_0 DONE
            _pkt(0b00010, 1, 450, 1),  # te DONE
            _pkt(0b10010, 1, 550, 0),  # vec512_vp0 GO
            _pkt(0b10010, 1, 650, 1),  # vec512_vp0 DONE
            _pkt(0b00101, 1, 650, 0),  # nl GO
            _pkt(0b00101, 1, 700, 1),  # nl DONE
            _pkt(0b10000, 0, 720, 0, lose_cnt=3, lose_type=1, looped=1),  # sync_mod loss marker
            _pkt(0b00000, 1, 900, 0),  # store GO
            _pkt(0b00000, 1, 1000, 1),  # store DONE
            struct.pack("<Q", _END_TAG),
        ]
    )
    # Test 32-bit timestamp wrap on tile 4: [0xFFFFFF00, 0x100000100) = 512 cyc
    tile4 = b"".join(
        [
            _pkt(0b00010, 1, 0xFFFFFF00, 0),
            _pkt(0b00010, 1, 0x00000100, 1),
            struct.pack("<Q", _END_TAG),
        ]
    )
    tiles = [b""] * 8
    tiles[0] = tile0.ljust(1024, b"\x00")
    tiles[4] = tile4.ljust(1024, b"\x00")

    parsed = parse_hw_macro_trace(tiles, ncore=2, hart_map=0x11111111, freq_hz=1e9)
    assert set(parsed["tiles"]) == {0, 4}

    t0 = parsed["tiles"][0]
    assert t0["total_cycles"] == 900
    assert t0["compute_busy_cycles"] == 350
    assert t0["dma_busy_cycles"] == 300
    assert t0["any_engine_busy_cycles"] == 600
    assert t0["overlap_cycles"] == 50
    assert t0["idle_bubble_cycles"] == 300
    assert t0["end_tag_seen"] is True
    assert t0["trace_loss"] == {"lose_cnt": 3, "lose_type": 1, "ddr_looped": True}
    assert t0["top_bubbles"][0]["duration_cycles"] == 200
    assert (t0["top_bubbles"][0]["prev_engine"], t0["top_bubbles"][0]["next_engine"]) == ("nl", "store")
    assert t0["top_bubbles"][1]["duration_cycles"] == 100
    assert (t0["top_bubbles"][1]["prev_engine"], t0["top_bubbles"][1]["next_engine"]) == ("te", "vec512_vp0")

    t4 = parsed["tiles"][4]
    assert t4["total_cycles"] == 512
    assert t4["engines"]["te"]["busy_cycles"] == 512

    json_path = export_perfetto_trace(parsed, tmp_path / "trace.json")
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert any(e.get("name") == "idle_bubble" for e in data["traceEvents"])
    assert any(e.get("name") == "te" and e.get("ph") == "X" for e in data["traceEvents"])

    gz_path = export_perfetto_trace(parsed, tmp_path / "trace.json.gz")
    with gzip.open(gz_path, "rt", encoding="utf-8") as fp:
        gz_data = json.load(fp)
    assert len(gz_data["traceEvents"]) == len(data["traceEvents"])

    summary = format_macro_trace_summary(parsed)
    assert "[tile 0]" in summary
    assert "[tile 4]" in summary
    assert "idle_bubble=33.3%" in summary
    assert "nl -> store" in summary


def test_sim_trace_to_macro_trace_and_compare(tmp_path: Path) -> None:
    hw_tiles = [b""] * 8
    hw_tiles[0] = b"".join(
        [
            _pkt(0b00001, 1, 100, 0),  # load1 [100, 200)
            _pkt(0b00001, 1, 200, 1),
            _pkt(0b00010, 1, 200, 0),  # te [200, 600)
            _pkt(0b00010, 1, 600, 1),
            _pkt(0b00000, 1, 600, 0),  # store [600, 700)
            _pkt(0b00000, 1, 700, 1),
            struct.pack("<Q", _END_TAG),
        ]
    ).ljust(1024, b"\x00")
    hw_parsed = parse_hw_macro_trace(hw_tiles, ncore=2, hart_map=0x1, freq_hz=1e9)

    sim_events = [
        {
            "tile_id": 0,
            "engine": "load1",
            "issue_cycle": 90,
            "start_cycle": 100,
            "end_cycle": 220,
            "work_units": 4096,
            "subname": "LOAD",
            "flags": 0,
        },
        {
            "tile_id": 0,
            "engine": "te",
            "issue_cycle": 180,
            "start_cycle": 220,
            "end_cycle": 660,
            "work_units": 16,
            "subname": "TE_W8",
            "flags": 0,
        },
        {
            "tile_id": 0,
            "engine": "store",
            "issue_cycle": 650,
            "start_cycle": 660,
            "end_cycle": 760,
            "work_units": 4096,
            "subname": "DMA_STORE",
            "flags": 0,
        },
    ]
    sim_parsed = sim_trace_to_macro_trace(sim_events, ncore=2, freq_hz=1e9, latency_cycles=660)
    assert sim_parsed["source"] == "sim"
    assert sim_parsed["tiles"][0]["total_cycles"] == 660
    assert sim_parsed["tiles"][0]["engines"]["te"]["busy_cycles"] == 440

    pf_path = export_perfetto_trace(sim_parsed, tmp_path / "sim_trace.json")
    pf_data = json.loads(pf_path.read_text(encoding="utf-8"))
    te_ev = next(e for e in pf_data["traceEvents"] if e.get("name") == "te:TE_W8")
    assert te_ev["args"]["work_units"] == 16
    assert te_ev["args"]["issue_cycle"] == 180

    diff = compare_macro_traces(sim_parsed, hw_parsed)
    assert diff["hw_total_cycles"] == 600
    assert diff["sim_total_cycles"] == 660
    assert diff["total_rel_err_pct"] == pytest.approx(10.0)
    assert diff["engines"]["te"]["avg_rel_err_pct"] == pytest.approx(10.0)
    assert diff["engines"]["load1"]["avg_rel_err_pct"] == pytest.approx(20.0)
    assert diff["engines"]["store"]["avg_rel_err_pct"] == pytest.approx(0.0)
    table = format_trace_comparison(diff)
    assert "ASIC vs xh2-sim Comparison" in table
    assert "te" in table
    assert "+10.0%" in table
