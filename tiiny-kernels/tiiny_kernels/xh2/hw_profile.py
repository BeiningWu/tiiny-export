"""Zero-invasive XH2 hardware MacroTrace wrapper, parser, bubble analyzer, and Perfetto exporter."""

from __future__ import annotations

import gzip
import json
import logging
import struct
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..kernel_op import KernelOp, as_kernel
from ..recipe import Kernel, TranslationUnit
from ..spec import KernelSpec, KernelSpecV2, Port


if TYPE_CHECKING:
    pass


_END_TAG = 0x616365456E64
_END_TAG_MASK = (1 << 48) - 1
_INNER_ENTRY = "__tk_macro_trace_inner"
_DEFAULT_BYTES_PER_TILE = 4 * 1024 * 1024
_DEFAULT_HART_MAP = 0x11111111
_COMPUTE_ENGINES = frozenset({"te", "nl", "vec512_vp0", "vec512_vp1", "vec512_vp2", "vec512_vp3"})
_DMA_ENGINES = frozenset({"load0", "load1", "store", "dma_0", "dma_1", "dma_2", "dma_3"})
_ACTIVE_ENGINES = _COMPUTE_ENGINES | _DMA_ENGINES
_ENGINE_ORDER = (
    "idle",
    "load0",
    "load1",
    "store",
    "dma_0",
    "dma_1",
    "dma_2",
    "dma_3",
    "te",
    "vec512_vp0",
    "vec512_vp1",
    "vec512_vp2",
    "vec512_vp3",
    "nl",
    "barrier",
    "sync",
    "sync_get",
    "sync_mod",
    "resizer",
    "load_ilm",
    "other",
)

_WRAPPER_SOURCE = """\
#define TARGET_XH2 true
#include "CppInclude.h"

HDPL_KEYWORD_DEVICE void __tk_macro_trace_inner(device::Context &ctx);

HDPL_KEYWORD_DEVICE void TIINY_ENTRY(device::Context &ctx) {
    const bool saved_enable  = ctx.enableProfile;
    const uint32_t saved_map = ctx.enableProfileHartMap;
    ctx.enableProfile        = true;
    ctx.enableProfileHartMap = static_cast<uint32_t>(TK_MACRO_TRACE_HART_MAP);

    const uint64_t logical_tile = static_cast<uint64_t>(ctx.coreId) * 4ULL + static_cast<uint64_t>(ctx.tileId);
    const uint64_t tile_bytes   = static_cast<uint64_t>(TK_MACRO_TRACE_BYTES_PER_TILE);
    device::TensorDesc tensor;
    tensor.addr                               = ctx.variableMemSpaces[TK_MACRO_TRACE_SLOT] + logical_tile * tile_bytes;
    tensor.shape                              = {static_cast<uint32_t>(tile_bytes)};
    std::array<device::TensorDesc, 1U> tensors = {tensor};
    const device::KernelConfig cfg            = {};

    primitive_xh2_profile_start(ctx, cfg, tensors);
    __tk_macro_trace_inner(ctx);
    primitive_xh2_profile_stop(ctx, cfg);
    device::barrier::alignRvInThisTile(ctx);

    ctx.enableProfile        = saved_enable;
    ctx.enableProfileHartMap = saved_map;
}
"""


def _tile_active(tile_id: int, hart_map: int) -> bool:
    if hart_map == 0:
        return tile_id in (0, 4)
    return bool((hart_map >> (tile_id * 4)) & 0xF)


def wrap_hw_macro_trace(
    kernel_or_op: Kernel | KernelOp,
    *,
    bytes_per_tile: int = _DEFAULT_BYTES_PER_TILE,
    hart_map: int = _DEFAULT_HART_MAP,
    name: str | None = None,
) -> Kernel:
    """Wrap any Kernel or KernelOp with hardware MacroTrace start/stop and an appended profile output port."""
    if type(bytes_per_tile) is not int or bytes_per_tile < 4096 or bytes_per_tile % 256 != 0:
        raise ValueError("bytes_per_tile must be an integer >= 4096 and a multiple of 256")
    if type(hart_map) is not int or not 0 <= hart_map <= 0xFFFFFFFF:
        raise ValueError("hart_map must be an integer in [0, 0xFFFFFFFF]")

    orig = as_kernel(kernel_or_op)
    spec = orig.spec
    ntiles = spec.ncore * 4
    profile_port = Port((ntiles, bytes_per_tile // 4), "64C", (1, 64), dtype="int32")
    wrapped_name = name if name is not None else f"{spec.name}_macro_trace"

    if isinstance(spec, KernelSpecV2):
        wrapped_spec = replace(spec, name=wrapped_name, outputs=(*spec.outputs, profile_port))
        profile_slot = spec.output_slot + len(spec.outputs)
    elif isinstance(spec, KernelSpec):
        wrapped_spec = KernelSpecV2(
            name=wrapped_name,
            inputs=spec.inputs,
            outputs=(spec.output, profile_port),
            ncore=spec.ncore,
            lut_header=spec.lut_header,
            writable_inputs=spec.writable_inputs,
        )
        profile_slot = spec.output_slot + 1
    else:
        raise TypeError(f"Unsupported spec type: {type(spec)!r}")

    existing_names = {u.name for u in orig.translation_units}
    wrapped_units: list[TranslationUnit] = []
    for unit in orig.translation_units:
        if unit.is_entry:
            inner_name = _INNER_ENTRY if unit.name == "entry" else unit.name
            if inner_name in existing_names:
                inner_name = f"{unit.name}_inner"
            inner_defines = tuple(entry for entry in unit.defines if entry[0] != "TIINY_ENTRY") + (
                ("TIINY_ENTRY", _INNER_ENTRY),
            )
            wrapped_units.append(
                TranslationUnit(
                    name=inner_name,
                    source=unit.source,
                    defines=inner_defines,
                    include_dirs=unit.include_dirs,
                    is_entry=False,
                    generated_headers=unit.generated_headers,
                )
            )
        else:
            wrapped_units.append(unit)

    wrapper_unit = TranslationUnit(
        name="__tk_macro_trace_wrapper",
        source=_WRAPPER_SOURCE,
        defines=(
            ("TK_MACRO_TRACE_SLOT", str(profile_slot)),
            ("TK_MACRO_TRACE_BYTES_PER_TILE", str(bytes_per_tile)),
            ("TK_MACRO_TRACE_HART_MAP", hex(hart_map)),
        ),
        is_entry=True,
    )
    wrapped_units.append(wrapper_unit)

    # _stock_qkv_entry() in rvv.py only recognizes the unwrapped PackedQKV TU name/symbol.
    check_rvv = False if (orig.check_rvv is None and orig.op_kind == "packed_qkv") else orig.check_rvv
    variant = f"{orig.variant}+macro_trace" if orig.variant else "macro_trace"
    return Kernel.from_spec(
        wrapped_spec,
        "",
        units=tuple(wrapped_units),
        lut=orig.lut,
        dependency=orig.dependency,
        op_kind=orig.op_kind,
        variant=variant,
        rv0_safe=False,
        check_rvv=check_rvv,
    )


def _normalize_tile_buffers(raw_tiles: Any, ntiles: int) -> list[bytes]:
    if isinstance(raw_tiles, (bytes, bytearray, memoryview)):
        raw = bytes(raw_tiles)
        if len(raw) % ntiles != 0:
            raise ValueError(f"Flat trace buffer size ({len(raw)}) must be divisible by ntiles ({ntiles})")
        chunk = len(raw) // ntiles
        return [raw[i * chunk : (i + 1) * chunk] for i in range(ntiles)]
    if hasattr(raw_tiles, "ndim") and hasattr(raw_tiles, "tobytes"):
        if raw_tiles.ndim != 2 or raw_tiles.shape[0] != ntiles:
            raise ValueError(f"Expected 2D array with shape ({ntiles}, words), got {getattr(raw_tiles, 'shape', None)}")
        return [bytes(raw_tiles[i].tobytes()) for i in range(ntiles)]
    if isinstance(raw_tiles, Sequence):
        if len(raw_tiles) != ntiles:
            raise ValueError(f"Expected {ntiles} tile buffers, got {len(raw_tiles)}")
        result: list[bytes] = []
        for item in raw_tiles:
            if isinstance(item, (bytes, bytearray, memoryview)):
                result.append(bytes(item))
            elif hasattr(item, "tobytes"):
                result.append(bytes(item.tobytes()))
            else:
                raise TypeError(f"Unsupported tile buffer type: {type(item)!r}")
        return result
    raise TypeError(f"Unsupported raw_tiles type: {type(raw_tiles)!r}")


def _merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    ordered = sorted((s, e) for s, e in intervals if e > s)
    if not ordered:
        return []
    merged: list[tuple[int, int]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def _interval_length(intervals: list[tuple[int, int]]) -> int:
    return sum(end - start for start, end in intervals)


def _complement_intervals(active: list[tuple[int, int]], start: int, end: int) -> list[tuple[int, int]]:
    if end <= start:
        return []
    gaps: list[tuple[int, int]] = []
    cursor = start
    for s, e in active:
        if e <= cursor:
            continue
        if s >= end:
            break
        if s > cursor:
            gaps.append((cursor, s))
        cursor = max(cursor, e)
    if cursor < end:
        gaps.append((cursor, end))
    return gaps


def _decode_tile_packets(buf: bytes, valid_opcodes: set[str]) -> dict[str, Any]:
    usable = (len(buf) // 8) * 8
    op_code_data: dict[str, list[list[int]]] = {code: [] for code in valid_opcodes}
    first_cycle: int | None = None
    last_cycle = 0
    packet_count = 0
    end_tag_seen = False
    max_lose_cnt = 0
    last_lose_type = 0
    ddr_looped = False
    last_raw_ts = 0
    epoch = 0

    for (word,) in struct.iter_unpack("<Q", memoryview(buf)[:usable]):
        if (word & _END_TAG_MASK) == _END_TAG:
            end_tag_seen = True
            break
        if word == 0:
            # Unused zero-filled tail when END_TAG is absent (e.g. truncated or synthetic buffer).
            continue
        packet_count += 1
        op_type = (word >> 47) & 0x1
        op_code = (word >> 42) & 0x1F
        op_cnt = (word >> 32) & 0x3FF
        raw_ts = word & 0xFFFFFFFF

        if raw_ts < last_raw_ts - (1 << 31):
            epoch += 1
        last_raw_ts = raw_ts
        ts = raw_ts + (epoch << 32)
        if ts != 0:
            first_cycle = ts if first_cycle is None else min(first_cycle, ts)
            last_cycle = max(last_cycle, ts)

        if op_code == 0b10000:  # Hardware fills loss counters only on sync_mod packets.
            lose_type = (word >> 48) & 0x3
            lose_cnt = (word >> 50) & 0x7F
            looped = bool((word >> 59) & 0x1)
            if lose_cnt or looped:
                max_lose_cnt = max(max_lose_cnt, lose_cnt)
                last_lose_type = lose_type
                ddr_looped = ddr_looped or looped
            continue
        hex_code = f"{op_code:02x}"
        if hex_code not in op_code_data:
            raise ValueError(f"Unknown XH2 MacroTrace opcode: 0x{hex_code} (ts={ts})")
        op_code_data[hex_code].append([op_cnt, ts, op_type])

    return {
        "op_code_data": op_code_data,
        "first_cycle": 0 if first_cycle is None else first_cycle,
        "last_cycle": last_cycle,
        "packet_count": packet_count,
        "end_tag_seen": end_tag_seen,
        "trace_loss": {
            "lose_cnt": max_lose_cnt,
            "lose_type": last_lose_type,
            "ddr_looped": ddr_looped,
        },
    }


def _find_neighbor_engines(
    all_records: list[tuple[int, int, str]], gap_start: int, gap_end: int
) -> tuple[str | None, str | None]:
    prev_engine: str | None = None
    prev_end = -1
    next_engine: str | None = None
    next_start = -1
    for start, end, engine in all_records:
        if end <= gap_start and end > prev_end:
            prev_end = end
            prev_engine = engine
        if start >= gap_end and (next_start == -1 or start < next_start):
            next_start = start
            next_engine = engine
    return prev_engine, next_engine


def _default_trace_loss() -> dict[str, Any]:
    return {"lose_cnt": 0, "lose_type": 0, "ddr_looped": False}


def build_macro_trace_from_intervals(
    tile_engine_intervals: dict[int, dict[str, list[tuple[Any, ...]]]],
    *,
    ncore: int = 2,
    hart_map: int = _DEFAULT_HART_MAP,
    freq_hz: float = 1_300_000_000.0,
    top_bubbles: int = 10,
    tile_bounds: dict[int, tuple[int, int]] | None = None,
    tile_meta: dict[int, dict[str, Any]] | None = None,
    source: str = "hw",
) -> dict[str, Any]:
    """Aggregate per-tile per-engine intervals into the unified MacroTrace timeline schema."""
    if ncore <= 0:
        raise ValueError("ncore must be positive")
    if freq_hz <= 0:
        raise ValueError("freq_hz must be positive")

    tiles: dict[int, dict[str, Any]] = {}
    for tile_id in sorted(tile_engine_intervals):
        unit_map = tile_engine_intervals[tile_id]
        meta = (tile_meta or {}).get(tile_id, {})
        bounds = (tile_bounds or {}).get(tile_id)
        engines: dict[str, dict[str, Any]] = {}
        compute_intervals: list[tuple[int, int]] = []
        dma_intervals: list[tuple[int, int]] = []
        active_records: list[tuple[int, int, str]] = []
        first_cycle: int | None = bounds[0] if bounds is not None else None
        last_cycle = bounds[1] if bounds is not None else 0
        total_events = 0

        for unit, raw_recs in unit_map.items():
            if not raw_recs:
                continue
            entry = engines.setdefault(unit, {"records": []})
            for rec in raw_recs:
                start = int(rec[0])
                dur = int(rec[1])
                estimated = bool(rec[2]) if len(rec) > 2 else False
                extra = rec[3] if len(rec) > 3 else None
                if dur < 0:
                    continue
                end = start + dur
                if extra is not None:
                    entry["records"].append((start, dur, estimated, extra))
                else:
                    entry["records"].append((start, dur, estimated))
                total_events += 1
                first_cycle = start if first_cycle is None else min(first_cycle, start)
                last_cycle = max(last_cycle, end)
                if unit in _COMPUTE_ENGINES:
                    compute_intervals.append((start, end))
                if unit in _DMA_ENGINES:
                    dma_intervals.append((start, end))
                if unit in _ACTIVE_ENGINES:
                    active_records.append((start, end, unit))

        if total_events == 0 and bounds is None:
            continue
        fc = 0 if first_cycle is None else first_cycle
        lc = max(fc, last_cycle)
        total_cycles = max(0, lc - fc)
        denom = float(total_cycles) if total_cycles > 0 else 1.0

        for unit, entry in engines.items():
            recs = sorted(entry["records"], key=lambda r: (r[0], r[1]))
            merged = _merge_intervals([(r[0], r[0] + r[1]) for r in recs])
            busy = _interval_length(merged)
            total_sum = sum(r[1] for r in recs)
            cmds = len(recs)
            entry["records"] = recs
            entry["cmd_count"] = cmds
            entry["busy_cycles"] = busy
            entry["sum_cycles"] = total_sum
            entry["utilization_pct"] = (100.0 * busy / denom) if total_cycles > 0 else 0.0
            entry["avg_cmd_cycles"] = (total_sum / cmds) if cmds > 0 else 0.0

        merged_compute = _merge_intervals(compute_intervals)
        merged_dma = _merge_intervals(dma_intervals)
        merged_active = _merge_intervals(compute_intervals + dma_intervals)
        compute_busy = _interval_length(merged_compute)
        dma_busy = _interval_length(merged_dma)
        active_busy = _interval_length(merged_active)
        overlap_cycles = max(0, compute_busy + dma_busy - active_busy)
        compute_only = max(0, active_busy - dma_busy)
        dma_only = max(0, active_busy - compute_busy)

        idle_intervals = _complement_intervals(merged_active, fc, lc)
        idle_cycles = _interval_length(idle_intervals)

        sorted_gaps = sorted(idle_intervals, key=lambda g: g[1] - g[0], reverse=True)[: max(0, top_bubbles)]
        bubbles = []
        for gap_start, gap_end in sorted_gaps:
            dur = gap_end - gap_start
            prev_eng, next_eng = _find_neighbor_engines(active_records, gap_start, gap_end)
            bubbles.append(
                {
                    "start_cycle": gap_start,
                    "end_cycle": gap_end,
                    "duration_cycles": dur,
                    "duration_us": dur * 1e6 / freq_hz,
                    "prev_engine": prev_eng,
                    "next_engine": next_eng,
                }
            )

        tiles[tile_id] = {
            "tile_id": tile_id,
            "first_cycle": fc,
            "last_cycle": lc,
            "total_cycles": total_cycles,
            "total_us": total_cycles * 1e6 / freq_hz,
            "packet_count": int(meta.get("packet_count", total_events)),
            "end_tag_seen": bool(meta.get("end_tag_seen", source != "hw")),
            "trace_loss": meta.get("trace_loss", _default_trace_loss()),
            "any_engine_busy_cycles": active_busy,
            "idle_bubble_cycles": idle_cycles,
            "idle_bubble_pct": (100.0 * idle_cycles / denom) if total_cycles > 0 else 0.0,
            "compute_busy_cycles": compute_busy,
            "compute_busy_pct": (100.0 * compute_busy / denom) if total_cycles > 0 else 0.0,
            "dma_busy_cycles": dma_busy,
            "dma_busy_pct": (100.0 * dma_busy / denom) if total_cycles > 0 else 0.0,
            "overlap_cycles": overlap_cycles,
            "overlap_pct": (100.0 * overlap_cycles / denom) if total_cycles > 0 else 0.0,
            "compute_only_cycles": compute_only,
            "dma_only_cycles": dma_only,
            "idle_intervals": idle_intervals,
            "top_bubbles": bubbles,
            "engines": engines,
        }

    return {
        "ncore": ncore,
        "hart_map": hart_map,
        "freq_hz": float(freq_hz),
        "source": source,
        "tiles": tiles,
    }


def parse_hw_macro_trace(
    raw_tiles: Any,
    *,
    ncore: int = 2,
    hart_map: int = _DEFAULT_HART_MAP,
    freq_hz: float = 1_300_000_000.0,
    top_bubbles: int = 10,
) -> dict[str, Any]:
    """Decode raw XH2 hardware MacroTrace tile buffers into engine timelines and bubble metrics."""
    from tcim.profile_tools.xh2_profile import OpCodeDataProcessor, Xh2Profile

    if ncore <= 0:
        raise ValueError("ncore must be positive")
    if freq_hz <= 0:
        raise ValueError("freq_hz must be positive")
    ntiles = ncore * 4
    buffers = _normalize_tile_buffers(raw_tiles, ntiles)
    target = Xh2Profile("xh2")
    valid_opcodes = set(target.get_opcode_list())
    logger = logging.getLogger("tiiny_kernels.xh2.hw_profile")
    logger.setLevel(logging.ERROR)
    logger.propagate = False
    if not logger.handlers:
        logger.addHandler(logging.NullHandler())

    tile_engine_intervals: dict[int, dict[str, list[tuple[Any, ...]]]] = {}
    tile_bounds: dict[int, tuple[int, int]] = {}
    tile_meta: dict[int, dict[str, Any]] = {}
    for tile_id, buf in enumerate(buffers):
        if not _tile_active(tile_id, hart_map):
            continue
        decoded = _decode_tile_packets(buf, valid_opcodes)
        if decoded["packet_count"] == 0:
            continue
        op_code_data_fmt, _ = OpCodeDataProcessor(tile_id, decoded["op_code_data"], target, logger).process()

        unit_map: dict[str, list[tuple[Any, ...]]] = {}
        for hex_code, timings in op_code_data_fmt.items():
            if not timings or not target.is_valid_opcode(hex_code):
                continue
            unit = target.get_function_unit(hex_code)
            if not unit:
                continue
            dst = unit_map.setdefault(unit, [])
            for rec in timings:
                start = int(rec[0])
                dur = int(rec[1])
                estimated = bool(rec[2]) if len(rec) > 2 else False
                if dur < 0:
                    continue
                dst.append((start, dur, estimated))

        tile_engine_intervals[tile_id] = unit_map
        tile_bounds[tile_id] = (decoded["first_cycle"], decoded["last_cycle"])
        tile_meta[tile_id] = {
            "packet_count": decoded["packet_count"],
            "end_tag_seen": decoded["end_tag_seen"],
            "trace_loss": decoded["trace_loss"],
        }

    return build_macro_trace_from_intervals(
        tile_engine_intervals,
        ncore=ncore,
        hart_map=hart_map,
        freq_hz=freq_hz,
        top_bubbles=top_bubbles,
        tile_bounds=tile_bounds,
        tile_meta=tile_meta,
        source="hw",
    )


def _event_field(ev: Any, key: str, default: Any = None) -> Any:
    if isinstance(ev, dict):
        return ev.get(key, default)
    return getattr(ev, key, default)


def sim_trace_to_macro_trace(
    events: Sequence[Any],
    *,
    ncore: int = 2,
    freq_hz: float = 1_300_000_000.0,
    top_bubbles: int = 10,
    latency_cycles: int = 0,
) -> dict[str, Any]:
    """Convert xh2-sim trace events into the same timeline schema as parse_hw_macro_trace."""
    tile_engine_intervals: dict[int, dict[str, list[tuple[Any, ...]]]] = {}
    for ev in events:
        tile_id = int(_event_field(ev, "tile_id", 0))
        engine = str(_event_field(ev, "engine", "other"))
        start = int(_event_field(ev, "start_cycle", 0))
        end = int(_event_field(ev, "end_cycle", start))
        dur = max(0, end - start)
        extra: dict[str, Any] = {}
        subname = _event_field(ev, "subname", "")
        if subname:
            extra["subname"] = str(subname)
        work_units = _event_field(ev, "work_units", None)
        if work_units is not None:
            extra["work_units"] = int(work_units)
        issue_cycle = _event_field(ev, "issue_cycle", None)
        if issue_cycle is not None:
            extra["issue_cycle"] = int(issue_cycle)
        flags = _event_field(ev, "flags", None)
        if flags is not None:
            extra["flags"] = int(flags)
        tile_engine_intervals.setdefault(tile_id, {}).setdefault(engine, []).append((start, dur, False, extra or None))

    tile_bounds: dict[int, tuple[int, int]] | None = None
    if latency_cycles > 0 and tile_engine_intervals:
        global_first = min(
            (r[0] for um in tile_engine_intervals.values() for recs in um.values() for r in recs),
            default=0,
        )
        tile_bounds = {}
        for tid, um in tile_engine_intervals.items():
            t_last = max((r[0] + r[1] for recs in um.values() for r in recs), default=0)
            tile_bounds[tid] = (global_first, max(t_last, global_first + int(latency_cycles)))

    return build_macro_trace_from_intervals(
        tile_engine_intervals,
        ncore=ncore,
        freq_hz=freq_hz,
        top_bubbles=top_bubbles,
        tile_bounds=tile_bounds,
        source="sim",
    )


def _rel_err_pct(sim_val: float, hw_val: float) -> float | None:
    if hw_val <= 0:
        return None if sim_val <= 0 else 100.0
    return 100.0 * (sim_val - hw_val) / hw_val


def compare_macro_traces(sim_parsed: dict[str, Any], hw_parsed: dict[str, Any]) -> dict[str, Any]:
    """Compare simulated and hardware MacroTrace timelines across total cycles and per-engine stats."""
    sim_tiles: dict[int, dict[str, Any]] = sim_parsed.get("tiles", {})
    hw_tiles: dict[int, dict[str, Any]] = hw_parsed.get("tiles", {})

    def _agg_total(tiles: dict[int, dict[str, Any]]) -> int:
        return max((int(t["total_cycles"]) for t in tiles.values()), default=0)

    def _agg_tile_avg(tiles: dict[int, dict[str, Any]], key: str) -> float:
        if not tiles:
            return 0.0
        return sum(float(t.get(key, 0.0)) for t in tiles.values()) / len(tiles)

    hw_total = _agg_total(hw_tiles)
    sim_total = _agg_total(sim_tiles)
    hw_compute = _agg_tile_avg(hw_tiles, "compute_busy_cycles")
    sim_compute = _agg_tile_avg(sim_tiles, "compute_busy_cycles")
    hw_dma = _agg_tile_avg(hw_tiles, "dma_busy_cycles")
    sim_dma = _agg_tile_avg(sim_tiles, "dma_busy_cycles")
    hw_overlap = _agg_tile_avg(hw_tiles, "overlap_cycles")
    sim_overlap = _agg_tile_avg(sim_tiles, "overlap_cycles")
    hw_idle = _agg_tile_avg(hw_tiles, "idle_bubble_cycles")
    sim_idle = _agg_tile_avg(sim_tiles, "idle_bubble_cycles")

    def _agg_engine(tiles: dict[int, dict[str, Any]], unit: str) -> tuple[int, float, float]:
        cmds = 0
        busy_vals: list[float] = []
        sum_cyc = 0.0
        for t in tiles.values():
            e = t.get("engines", {}).get(unit)
            if e:
                cmds += int(e["cmd_count"])
                busy_vals.append(float(e["busy_cycles"]))
                sum_cyc += float(e["sum_cycles"])
        avg_busy = (sum(busy_vals) / len(busy_vals)) if busy_vals else 0.0
        avg_cmd = (sum_cyc / cmds) if cmds > 0 else 0.0
        return cmds, avg_busy, avg_cmd

    all_units = sorted(
        {u for tiles in (hw_tiles, sim_tiles) for t in tiles.values() for u in t.get("engines", {})},
        key=lambda u: (_thread_sort_index(u), u),
    )
    engines_diff: dict[str, dict[str, Any]] = {}
    for unit in all_units:
        hw_cmds, hw_busy, hw_avg = _agg_engine(hw_tiles, unit)
        sim_cmds, sim_busy, sim_avg = _agg_engine(sim_tiles, unit)
        engines_diff[unit] = {
            "hw_cmd_count": hw_cmds,
            "sim_cmd_count": sim_cmds,
            "hw_busy_cycles": hw_busy,
            "sim_busy_cycles": sim_busy,
            "hw_avg_cyc": hw_avg,
            "sim_avg_cyc": sim_avg,
            "busy_rel_err_pct": _rel_err_pct(sim_busy, hw_busy),
            "avg_rel_err_pct": _rel_err_pct(sim_avg, hw_avg),
        }

    return {
        "hw_freq_hz": float(hw_parsed.get("freq_hz", 1_300_000_000.0)),
        "sim_freq_hz": float(sim_parsed.get("freq_hz", 1_300_000_000.0)),
        "hw_active_tiles": len(hw_tiles),
        "sim_active_tiles": len(sim_tiles),
        "hw_total_cycles": hw_total,
        "sim_total_cycles": sim_total,
        "total_rel_err_pct": _rel_err_pct(float(sim_total), float(hw_total)),
        "hw_compute_busy_cycles": hw_compute,
        "sim_compute_busy_cycles": sim_compute,
        "compute_busy_err_pct": _rel_err_pct(sim_compute, hw_compute),
        "hw_dma_busy_cycles": hw_dma,
        "sim_dma_busy_cycles": sim_dma,
        "dma_busy_err_pct": _rel_err_pct(sim_dma, hw_dma),
        "hw_overlap_cycles": hw_overlap,
        "sim_overlap_cycles": sim_overlap,
        "overlap_err_pct": _rel_err_pct(sim_overlap, hw_overlap),
        "hw_idle_bubble_cycles": hw_idle,
        "sim_idle_bubble_cycles": sim_idle,
        "idle_bubble_err_pct": _rel_err_pct(sim_idle, hw_idle),
        "engines": engines_diff,
    }


def _fmt_err(val: float | None) -> str:
    return "   n/a" if val is None else f"{val:+6.1f}%"


def format_trace_comparison(diff: dict[str, Any]) -> str:
    """Format a compact ASIC vs xh2-sim MacroTrace comparison table."""
    lines = [
        f"ASIC vs xh2-sim Comparison (hw_tiles={diff['hw_active_tiles']}, sim_tiles={diff['sim_active_tiles']})",
        f"  total_cycles: hw={diff['hw_total_cycles']} sim={diff['sim_total_cycles']} "
        f"err={_fmt_err(diff['total_rel_err_pct'])}",
        f"  compute_busy: hw={diff['hw_compute_busy_cycles']:.0f} sim={diff['sim_compute_busy_cycles']:.0f} "
        f"err={_fmt_err(diff['compute_busy_err_pct'])}",
        f"  dma_busy:     hw={diff['hw_dma_busy_cycles']:.0f} sim={diff['sim_dma_busy_cycles']:.0f} "
        f"err={_fmt_err(diff['dma_busy_err_pct'])}",
        f"  overlap:      hw={diff['hw_overlap_cycles']:.0f} sim={diff['sim_overlap_cycles']:.0f} "
        f"err={_fmt_err(diff['overlap_err_pct'])}",
        f"  idle_bubble:  hw={diff['hw_idle_bubble_cycles']:.0f} sim={diff['sim_idle_bubble_cycles']:.0f} "
        f"err={_fmt_err(diff['idle_bubble_err_pct'])}",
        f"  {'engine':12s} {'hw_cmd':>7s} {'sim_cmd':>7s} {'hw_busy':>9s} {'sim_busy':>9s} {'busy_err':>8s} "
        f"{'hw_avg':>8s} {'sim_avg':>8s} {'avg_err':>8s}",
    ]
    for unit, e in diff["engines"].items():
        lines.append(
            f"  {unit:12s} {e['hw_cmd_count']:7d} {e['sim_cmd_count']:7d} "
            f"{e['hw_busy_cycles']:9.0f} {e['sim_busy_cycles']:9.0f} {_fmt_err(e['busy_rel_err_pct']):>8s} "
            f"{e['hw_avg_cyc']:8.1f} {e['sim_avg_cyc']:8.1f} {_fmt_err(e['avg_rel_err_pct']):>8s}"
        )
    return "\n".join(lines)


def _thread_sort_index(name: str) -> int:
    try:
        return _ENGINE_ORDER.index(name)
    except ValueError:
        return len(_ENGINE_ORDER)


def export_perfetto_trace(parsed: dict[str, Any], output_path: str | Path) -> Path:
    """Export parsed hardware MacroTrace data to Chrome Trace Event JSON (.json or .json.gz) for Perfetto."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    freq_hz = float(parsed["freq_hz"])
    us_scale = 1e6 / freq_hz
    tiles: dict[int, dict[str, Any]] = parsed["tiles"]

    global_start = min((t["first_cycle"] for t in tiles.values()), default=0)
    events: list[dict[str, Any]] = []

    for tile_id in sorted(tiles):
        tile = tiles[tile_id]
        pid = int(tile_id)
        events.append({"name": "process_name", "ph": "M", "pid": pid, "args": {"name": f"tile_{tile_id}"}})
        events.append({"name": "process_sort_index", "ph": "M", "pid": pid, "args": {"sort_index": pid}})

        unit_names = sorted(
            {"idle", *tile["engines"].keys()},
            key=lambda u: (_thread_sort_index(u), u),
        )
        tid_map = {name: idx for idx, name in enumerate(unit_names)}
        for name, tid in tid_map.items():
            events.append({"name": "thread_name", "ph": "M", "pid": pid, "tid": tid, "args": {"name": name}})
            events.append({"name": "thread_sort_index", "ph": "M", "pid": pid, "tid": tid, "args": {"sort_index": tid}})

        idle_tid = tid_map["idle"]
        for gap_start, gap_end in tile["idle_intervals"]:
            dur = gap_end - gap_start
            events.append(
                {
                    "name": "idle_bubble",
                    "cat": "bubble",
                    "ph": "X",
                    "pid": pid,
                    "tid": idle_tid,
                    "ts": (gap_start - global_start) * us_scale,
                    "dur": dur * us_scale,
                    "args": {"start_cycle": gap_start, "dur_cycles": dur},
                }
            )

        for unit, info in tile["engines"].items():
            tid = tid_map[unit]
            for rec in info["records"]:
                start = rec[0]
                dur = rec[1]
                estimated = rec[2]
                extra = rec[3] if len(rec) > 3 else None
                args: dict[str, Any] = {"start_cycle": start, "dur_cycles": dur, "estimated": estimated}
                name = unit
                if isinstance(extra, dict):
                    args.update(extra)
                    if extra.get("subname"):
                        name = f"{unit}:{extra['subname']}"
                events.append(
                    {
                        "name": name,
                        "cat": "compute" if unit in _COMPUTE_ENGINES else "dma" if unit in _DMA_ENGINES else "sync",
                        "ph": "X",
                        "pid": pid,
                        "tid": tid,
                        "ts": (start - global_start) * us_scale,
                        "dur": dur * us_scale,
                        "args": args,
                    }
                )

    payload = json.dumps({"traceEvents": events, "displayTimeUnit": "ns"})
    if out.suffix == ".gz":
        with gzip.open(out, "wt", encoding="utf-8") as fp:
            fp.write(payload)
    else:
        out.write_text(payload, encoding="utf-8")
    return out


def format_macro_trace_summary(parsed: dict[str, Any]) -> str:
    """Format a compact multi-tile summary of engine utilization, overlap, and idle bubbles."""
    freq_ghz = float(parsed["freq_hz"]) / 1e9
    tiles: dict[int, dict[str, Any]] = parsed["tiles"]
    if not tiles:
        return "MacroTrace: no active tile packets decoded."

    lines = [f"MacroTrace Summary (freq={freq_ghz:.3f} GHz, active_tiles={len(tiles)})"]
    for tile_id in sorted(tiles):
        t = tiles[tile_id]
        loss = t["trace_loss"]
        lines.append(
            f"\n[tile {tile_id}] total={t['total_cycles']} cyc ({t['total_us']:.2f} us) "
            f"pkts={t['packet_count']} end_tag={t['end_tag_seen']} "
            f"loss=(cnt={loss['lose_cnt']}, type={loss['lose_type']}, looped={loss['ddr_looped']})"
        )
        lines.append(
            f"  compute={t['compute_busy_pct']:.1f}% ({t['compute_busy_cycles']} cyc) | "
            f"dma={t['dma_busy_pct']:.1f}% ({t['dma_busy_cycles']} cyc) | "
            f"overlap={t['overlap_pct']:.1f}% ({t['overlap_cycles']} cyc) | "
            f"idle_bubble={t['idle_bubble_pct']:.1f}% ({t['idle_bubble_cycles']} cyc)"
        )
        lines.append(f"  {'engine':12s} {'cmds':>6s} {'busy_cyc':>10s} {'busy%':>7s} {'avg_cyc':>9s}")
        for unit in sorted(t["engines"], key=lambda u: (_thread_sort_index(u), u)):
            e = t["engines"][unit]
            lines.append(
                f"  {unit:12s} {e['cmd_count']:6d} {e['busy_cycles']:10d} "
                f"{e['utilization_pct']:6.1f}% {e['avg_cmd_cycles']:9.1f}"
            )
        if t["top_bubbles"]:
            lines.append("  top bubbles:")
            for b in t["top_bubbles"]:
                lines.append(
                    f"    @{b['start_cycle']} dur={b['duration_cycles']} cyc ({b['duration_us']:.2f} us) "
                    f"{b['prev_engine'] or '-'} -> {b['next_engine'] or '-'}"
                )
    return "\n".join(lines)
