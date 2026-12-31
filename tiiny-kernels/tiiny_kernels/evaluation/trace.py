"""Correlate observed ISIM events with exact inlined DSL call sites when DWARF is available."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

from ..xh2.debug import MacroTraceReport, inline_source_lines


if TYPE_CHECKING:
    from ..xh2.isim import SimResult


def trace_summary(result: SimResult, trace: MacroTraceReport, plan: dict, destination: Path) -> dict:
    """Keep aggregate counts in the ledger and the PC index with the raw trace."""
    source_map = dict(plan.get("source_map", ()))
    lines = {}
    symbolization = None
    if source_map and result.debug_symbols_path:
        lines, symbolization = inline_source_lines(
            result, set(trace.pc_counts), plan.get("entry_file"), set(source_map)
        )
    sources = {node["id"]: node for node in plan.get("expressions", ())}
    index = {}
    for pc, count in trace.pc_counts.items():
        line = lines.get(pc)
        if line is None:
            continue
        node = sources[source_map[line]]
        item = index.setdefault(
            hex(pc),
            dict(entry_line=line, node=node["id"], op=node["op"], file=plan["file"], line=node["line"], events=0),
        )
        item["events"] += count
    if index:
        (destination / "expressions.json").write_text(json.dumps(index, sort_keys=True, indent=2) + "\n")
    counts = trace.macro_counts
    summary = dict(
        tiles=len(trace.tile_counts),
        macro_counts=counts,
        payload_bytes=trace.payload_bytes,
        mapped_pcs=len(index),
        symbolization=symbolization,
    )
    # Out-of-line device calls can lose the entry frame. Keep plan-level attribution
    # separate from expressions.json, which requires an exact DWARF location.
    if plan.get("command_sources"):
        summary["command_sources"] = {
            command: dict(
                source="plan",
                node=node,
                op=sources[node]["op"],
                file=plan["file"],
                line=sources[node]["line"],
                events=counts.get(command, 0),
            )
            for command, node in plan["command_sources"].items()
        }
    return summary
