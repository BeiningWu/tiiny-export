"""DWARF symbolication, readable diagnostics, and ISIM macro trace reporting."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from bisect import bisect_right
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import sdk
from .bundle import sha
from .execution import DMS, CommandBarrier, Drain, ExecutionPlan, Issue, Wait
from .signals import SDK_BARRIER4_BASE


if TYPE_CHECKING:
    from .isim import SimResult


_DEFAULT_ELF_BASE = 0x40000
_FUNC_RE = re.compile(r"^([0-9a-fA-F]+)\s+\w+\s+F\s+KERNEL\s+([0-9a-fA-F]+)\s+(?:\.hidden )?(.+)$", re.MULTILINE)
_LABEL_RE = re.compile(r"^([0-9a-fA-F]+) <.+>:$")
_LINE_RE = re.compile(r"^;\s+(.+):(\d+)\s*$")
_INSN_RE = re.compile(r"^\s*([0-9a-fA-F]+):\s+(.+?)\s*$")
_ERROR_PC_RE = re.compile(r"\bpc=0x[0-9a-fA-F]+->0x([0-9a-fA-F]+)\b")
_SINGLE_PC_RE = re.compile(r"\bpc=0x([0-9a-fA-F]+)\b")
_MACRO_SEP_RE = re.compile(r"^\*{5,}\s*$")
_MACRO_HEADER_RE = re.compile(
    r"^\[proc:(\d+)\]\[([^\]]+)\](?:\((\d+)'th\))?(?:\[pc=0x([0-9a-fA-F]+)\])?(?:\[dev=(\d+)\])?\s*$"
)


@dataclass(frozen=True)
class SymbolInfo:
    """Resolved ELF symbol and source location for one runtime PC."""

    elf_pc: int
    function: str
    file: str | None = None
    line: int | None = None
    insn: str | None = None
    source_line: str | None = None

    def format_short(self) -> str:
        parts = [self.function]
        if self.file and self.line:
            parts.append(f"({Path(self.file).name}:{self.line})")
        elif self.file:
            parts.append(f"({Path(self.file).name})")
        if self.insn:
            parts.append(f"[{self.insn}]")
        text = " ".join(parts)
        if self.source_line:
            text = f"{text} | {self.source_line}"
        return text


@dataclass(frozen=True)
class MacroEvent:
    """One parsed entry from an ISIM ``core_instr*.txt`` macro instruction log."""

    proc: int
    tile: int
    name: str
    order: int | None = None
    pc: int | None = None
    device: int | None = None
    indicator: int | None = None
    fields: dict[str, str] = field(default_factory=dict)
    symbol: SymbolInfo | None = None


def _sender_target_matches(event: MacroEvent, target: int | None, cross_core: bool) -> bool:
    """DMS acknowledges one peer on this chip. Old traces may omit either mask."""
    for key in ("out_cid", "out_tid"):
        if key not in event.fields:
            continue
        try:
            mask = int(event.fields[key], 0)
        except ValueError:
            return False
        if not 0 < mask < 256 or mask.bit_count() != 1:
            return False
        index = mask.bit_length() - 1
        if key == "out_cid":
            if event.device is not None and index != event.device:
                return False
            continue
        # ISIM logs tiles in core order. The DMA mask interleaves their physical cores.
        core, local = divmod(event.tile, 4)
        dst_tile, dst_core = divmod(index, 2)
        if dst_core != (1 - core if cross_core else core):
            return False
        if target is not None:
            return dst_tile == target  # Fanout includes one local SMS copy.
        return cross_core or dst_tile != local
    return True


def _core_alignment_end(events: tuple[MacroEvent, ...], index: int) -> int | None:
    """Check the three peer waits, three notifications and dp_sync after an aligned RV drain."""
    core, tile = divmod(events[index].tile, 4)
    device = events[index].device
    rv0 = (i for i in range(index + 1, len(events)) if events[i].proc % 4 == 0)
    for source in range(4):
        signal = SDK_BARRIER4_BASE + source
        if source != tile:
            wait = next(rv0, None)
            if wait is None or events[wait].name != "SYNC" or events[wait].indicator != signal:
                return None
            continue
        for target in range(4):
            if target == tile:
                continue
            pos = next(rv0, None)
            if pos is None:
                return None
            notify = events[pos]
            if notify.name != "SYNC_IND_MOD" or notify.indicator != signal:
                return None
            op = notify.fields.get("mod_op", "").split(",", 1)[0].strip()
            if op != "1" or notify.fields.get("tile_id") != str(target):
                return None
            if "core_id" in notify.fields and notify.fields["core_id"] != str(core):
                return None
            if device is not None and notify.device not in (None, device):
                return None
            chip = notify.device if notify.device is not None else device
            if chip is not None and "chip_id" in notify.fields and notify.fields["chip_id"] != str(chip):
                return None
    end = next(rv0, None)
    return end + 1 if end is not None and events[end].name == "barrier_dp_sync" else None


@dataclass(frozen=True)
class MacroTraceReport:
    """Per-tile summary and parsed event streams from an ISIM macro trace directory."""

    trace_dir: Path
    tile_events: dict[int, tuple[MacroEvent, ...]]
    tile_counts: dict[int, dict[str, int]]
    files: tuple[Path, ...]
    pc_counts: dict[int, int] = field(default_factory=dict)
    payload_bytes: dict[str, int | None] = field(default_factory=dict)

    @property
    def macro_counts(self) -> dict[str, int]:
        """All observed commands, including waits and per-hart barriers."""
        totals = Counter()
        for counts in self.tile_counts.values():
            totals.update(counts)
        return dict(totals)

    def find_execution(self, plan: ExecutionPlan, *, tile: int) -> tuple[tuple[int, int], ...]:
        """Locate matching RV0 signal sequences as half-open indices into tile_events[tile].

        Check local signaling commands, RV drains, explicit command barriers and the tile's waits.
        Compare routed sync modes, DMS scopes and sender fanout targets when logged. SM2WB and legacy routed loads
        without issuer information contribute waits only.
        This checks signal order, without comparing addresses or elapsed time.
        """
        if len(self.tile_events[tile]) < sum(self.tile_counts.get(tile, {}).values()):
            raise ValueError("Execution matching needs the complete event stream for this tile")
        engines = {
            "TE": "te",
            "NL_FP": "nl",
            "LOAD": "load",
            "DMA_STORE": "store",
            "DMA_SM2SM": "sm2sm",
            "DMA_TRANSPOSE": "transpose",
        }
        issued = {e.name: e for e in plan.events if isinstance(e, Issue)}
        signals = {s for group in issued.values() for s in group.signals}
        expected = []
        routes = {}
        alignments = []
        command_barriers = False
        for event in plan.events:
            if isinstance(event, Drain):
                if event.align_core:
                    alignments.append(len(expected))
                expected.append(("dp_all", None))
            elif isinstance(event, CommandBarrier):
                command_barriers = True
                expected.append((event.scope, None))
            elif isinstance(event, Wait):
                expected.extend(("wait", s) for s in issued[event.name].wait_signals(tile))
            else:
                for index, (indicator, mode) in enumerate(event.emissions(tile)):
                    if mode is not None and event.route is not None:
                        target = index % 4 if event.route.sender_parts else None
                        routes[len(expected)] = mode, target, event.route.cross_core
                    expected.append((event.engine, indicator))

        indices = []
        observed = []
        alignment_ends = {}
        skip_until = 0
        for index, macro in enumerate(self.tile_events[tile]):
            if index < skip_until or macro.proc % 4:
                continue
            if macro.name == "barrier_dp_all":
                engine = "dp_all"
                if alignments:
                    # Collapse only complete SDK handshakes. Their private waits can reuse
                    # the same indicator as an issue before or after the aligned drain.
                    aligned = _core_alignment_end(self.tile_events[tile], index)
                    if aligned is not None:
                        alignment_ends[index] = skip_until = aligned
            elif macro.name == "BARRIER" and command_barriers:
                # 4RV is a hart rendezvous. Only 4T/ALL are command barriers.
                code = macro.fields.get("barrier type", "").split(",", 1)[0].strip()
                engine = {"1": "4t", "2": "all"}.get(code)
                if engine is None:
                    continue
            elif macro.indicator not in signals:
                continue
            elif macro.name == "SYNC":
                engine = "wait"
            else:
                engine = "vp" if macro.name.startswith("VEC_") else engines.get(macro.name)
                enabled = macro.fields.get("sync_sms_en", macro.fields.get("sync_en", "1"))
                if engine is None or enabled.split(",", 1)[0].strip() == "0":
                    continue
            indices.append(index)
            observed.append((engine, macro.indicator))
        size = len(expected)
        if not size:
            return ()

        def match_end(start: int) -> int | None:
            end = indices[start + size - 1] + 1
            for offset, (mode, target, cross_core) in routes.items():
                macro = self.tile_events[tile][indices[start + offset]]
                logged = macro.fields.get("sync_en", "").split(",", 1)[0].strip()
                sender_only = mode == DMS or target is not None
                if (logged or sender_only) and logged != str(mode):
                    return None
                if sender_only and not _sender_target_matches(macro, target, cross_core):
                    return None
            for offset in alignments:
                aligned = alignment_ends.get(indices[start + offset])
                if aligned is None:
                    return None
                end = max(end, aligned)
            return end

        return tuple(
            (indices[i], end)
            for i, first in enumerate(observed)
            if first == expected[0] and observed[i : i + size] == expected and (end := match_end(i)) is not None
        )

    def format_summary(self, *, max_events_per_tile: int = 20) -> str:
        lines = [f"Macro Trace ({self.trace_dir}): {len(self.files)} file(s)"]
        if not self.tile_events:
            lines.append("  (no macro events recorded)")
            return "\n".join(lines)
        if self.payload_bytes:
            sizes = (f"{name}={n if n is not None else 'unknown'}" for name, n in sorted(self.payload_bytes.items()))
            lines.append("  DMA payload (bytes) " + ", ".join(sizes))
        for tile in sorted(self.tile_events):
            events = self.tile_events[tile]
            counts = self.tile_counts.get(tile, {})
            ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
            hist = ", ".join(f"{name}={count}" for name, count in ordered)
            total = sum(counts.values()) if counts else len(events)
            lines.append(f"  tile[{tile}]: {total} events ({hist})")
            if max_events_per_tile <= 0:
                continue
            head = events[:max_events_per_tile]
            omitted = total - len(head)
            for ev in head:
                order_tag = f"#{ev.order} " if ev.order is not None else ""
                ind_tag = f" ind={ev.indicator}" if ev.indicator is not None else ""
                pc_tag = f" pc=0x{ev.pc:x}" if ev.pc is not None else ""
                loc = ""
                if ev.symbol is not None and ev.symbol.file and ev.symbol.line:
                    loc = f" @ {Path(ev.symbol.file).name}:{ev.symbol.line}"
                lines.append(f"    {order_tag}{ev.name}{ind_tag}{pc_tag}{loc}")
            if omitted > 0:
                lines.append(f"    ... ({omitted} more events)")
        return "\n".join(lines)


def _snapshot_sources(elf: Path, pc_map: dict) -> dict[str, dict[str, str]]:
    """Store only referenced lines. Never annotate old PCs from a newer checkout."""
    locations: dict[str, set[int]] = {}
    for entry in pc_map.values():
        if entry["file"] and entry["line"]:
            locations.setdefault(entry["file"], set()).add(entry["line"])
    sources = {}
    built = elf.stat().st_mtime_ns
    for file, numbers in locations.items():
        path = Path(file)
        # DWARF already points to the published path while this link is still staged.
        if path.name == "launcher.cpp" and (elf.parent / path.name).is_file():
            path = elf.parent / path.name
        try:
            if not path.is_file() or path.stat().st_mtime_ns > built:
                continue
            lines = path.read_text(errors="replace").splitlines()
        except OSError:
            continue
        sources[file] = {str(i): lines[i - 1].strip() for i in sorted(numbers) if 0 < i <= len(lines)}
    return sources


def _parse_disassembly(dump: str) -> dict[str, Any]:
    # Only sized ELF functions own code. Demangled names can contain nested angle
    # brackets and local relocation labels can occur in the middle of a function.
    table, _, code = dump.partition("Disassembly of section KERNEL:")
    functions = []
    for match in _FUNC_RE.finditer(table):
        address, size, name = match.groups()
        addr, length = int(address, 16), int(size, 16)
        if length:
            functions.append({"addr": addr, "end": addr + length, "name": name.strip()})
    functions.sort(key=lambda entry: entry["addr"])
    starts = [entry["addr"] for entry in functions]
    elf_base = next((f["addr"] for f in functions if f["name"] == "_start"), min(starts, default=_DEFAULT_ELF_BASE))
    pc_map = {}
    file = line = None
    for text in code.splitlines():
        label = _LABEL_RE.match(text)
        if label and int(label[1], 16) in starts:
            file = line = None
            continue
        location = _LINE_RE.match(text)
        if location:
            file, line = location[1].strip(), int(location[2])
            continue
        insn = _INSN_RE.match(text)
        if not insn:
            continue
        pc = int(insn[1], 16)
        index = bisect_right(starts, pc) - 1
        if index < 0 or pc >= functions[index]["end"]:
            continue
        pc_map[hex(pc)] = {"func": functions[index]["name"], "file": file, "line": line, "insn": insn[2].strip()}
    return {"elf_base": elf_base, "functions": functions, "pc_map": pc_map}


def build_debug_symbols(debug_elf: str | Path, out_json: str | Path | None = None) -> dict[str, Any]:
    """Index KERNEL functions and DWARF lines. The ELF path is relative to the index when saved."""
    elf = Path(debug_elf).expanduser().resolve()
    out_path = Path(out_json).expanduser().resolve() if out_json is not None else None
    digest = sha(elf)
    elf_name = os.path.relpath(elf, out_path.parent) if out_path else str(elf)
    if out_path is not None and out_path.is_file():
        saved = json.loads(out_path.read_text())
        if "sources" in saved and saved.get("elf_sha256") == digest and saved.get("elf") == elf_name:
            return saved
    dump = subprocess.check_output(
        [sdk.tool_path("llvm-objdump"), "-t", "-j", "KERNEL", "-d", "-l", "--demangle", "--no-show-raw-insn", str(elf)],
        text=True,
    )
    symbols = dict(elf=elf_name, elf_sha256=digest, **_parse_disassembly(dump))
    symbols["sources"] = _snapshot_sources(elf, symbols["pc_map"])
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(out_path.suffix + ".tmp")
        tmp.write_text(json.dumps(symbols))
        tmp.replace(out_path)
    return symbols


def _inline_lines(text: str, entry: str, lines: set[int]) -> dict[int, int]:
    """Both symbolizers print address groups in innermost-to-outermost order."""
    result = {}
    address = None
    for row in text.splitlines():
        if re.fullmatch(r"0x[\da-fA-F]+", row):
            address = int(row, 16)
        elif address is not None and address not in result:
            frame = re.fullmatch(r"(.+?):(\d+)(?::\d+)?(?: \(discriminator \d+\))?", row)
            if frame and Path(frame[1]).name == entry and int(frame[2]) in lines:
                result[address] = int(frame[2])
    return result


def inline_source_lines(
    result: SimResult, pcs: set[int], entry: str | None, lines: set[int]
) -> tuple[dict[int, int], dict]:
    """Resolve only exact generated call sites. Preserve tool failures even when the fallback succeeds."""
    if not entry or not result.debug_symbols_path or not result.kernel_rv_base:
        return {}, dict(status="missing_debug_info")
    symbols = json.loads(result.debug_symbols_path.read_bytes())
    offset = result.kernel_rv_base - symbols["elf_base"]
    addresses = "".join(f"{pc - offset:#x}\n" for pc in sorted(pcs) if pc >= result.kernel_rv_base)
    if not addresses:
        return {}, dict(status="no_pcs")
    try:
        llvm = sdk.tool_path("llvm-symbolizer")
    except (ImportError, OSError, RuntimeError):
        llvm = "llvm-symbolizer"
    commands = [
        (llvm, "--print-address", "--inlines", "--functions=none", f"--obj={result.debug_elf}"),
        ("addr2line", "-ai", "-e", str(result.debug_elf)),
    ]
    warnings = []
    status = "unavailable"
    for name, *args in commands:
        tool = shutil.which(name)
        if not tool:
            warnings.append(f"{name} unavailable")
            continue
        try:
            output = subprocess.run(
                [tool, *args], input=addresses, text=True, capture_output=True, check=True, timeout=10
            )
        except (OSError, subprocess.SubprocessError) as exc:
            status = "failed"
            warnings.append(f"{tool}: {exc}")
            continue
        if output.stderr:
            warnings.append(output.stderr.strip()[-512:])
        frames = _inline_lines(output.stdout, entry, lines)
        mapped = {addr + offset: line for addr, line in frames.items() if addr + offset in pcs}
        if mapped:
            return mapped, dict(status="mapped", tool=tool, warnings=warnings)
        status = "no_match"
        warnings.append(f"{tool}: no matching call sites in {entry}")
    return {}, dict(status=status, warnings=warnings)


def symbolize_pc(
    symbols: Mapping[str, Any] | None,
    runtime_pc: int,
    kernel_rv_base: int,
) -> SymbolInfo | None:
    """Translate a runtime XH2 PC into function, file, line, disassembly, and source text."""
    if not symbols or runtime_pc == 0 or kernel_rv_base == 0:
        return None
    elf_base = int(symbols.get("elf_base", _DEFAULT_ELF_BASE))
    if runtime_pc < kernel_rv_base:
        return None
    elf_pc = runtime_pc - kernel_rv_base + elf_base
    pc_map: Mapping[str, Any] = symbols.get("pc_map", {})

    entry = pc_map.get(hex(elf_pc))
    if entry is not None:
        file_path = entry.get("file")
        line_no = entry.get("line")
        return SymbolInfo(
            elf_pc=elf_pc,
            function=str(entry.get("func", "<unknown>")),
            file=str(file_path) if file_path else None,
            line=int(line_no) if line_no is not None else None,
            insn=str(entry.get("insn")) if entry.get("insn") else None,
            source_line=symbols.get("sources", {}).get(file_path, {}).get(str(line_no)),
        )

    for func in symbols.get("functions", ()):
        if int(func["addr"]) <= elf_pc < int(func.get("end", 0)):
            return SymbolInfo(elf_pc=elf_pc, function=str(func["name"]))
    return None


def annotate_diagnostics(
    text: str,
    symbols: Mapping[str, Any] | None,
    kernel_rv_base: int,
) -> str:
    """Append source-location annotations under diagnostic lines containing runtime PCs."""
    if not text or not symbols or not kernel_rv_base:
        return text
    out_lines: list[str] = []
    for line in text.splitlines():
        out_lines.append(line)
        match = _ERROR_PC_RE.search(line) or _SINGLE_PC_RE.search(line)
        if not match:
            continue
        runtime_pc = int(match.group(1), 16)
        info = symbolize_pc(symbols, runtime_pc, kernel_rv_base)
        if info is not None:
            out_lines.append(f"    @ {info.format_short()}")
    return "\n".join(out_lines)


def _parse_indicator(fields: Mapping[str, str]) -> int | None:
    for key in ("sync_indicator", "indicator_to_mod", "indicator"):
        val = fields.get(key)
        if val is None:
            continue
        token = val.split(",", 1)[0].strip()
        try:
            return int(token, 0)
        except ValueError:
            continue
    return None


# ISIM prints LOAD source and STORE destination shapes in bytes. Local DMA
# shapes count 16-byte SM words, regardless of element precision.
_PAYLOAD_SHAPES = {
    "LOAD": (1, ("src_d1", "src_d2", "src_d3")),
    "DMA_STORE": (1, ("dst_d0", "dst_d1", "dst_d2")),
    "DMA_SM2SM": (16, ("d1", "d2", "d3")),
    "DMA_SM2WB": (16, ("d1", "d2", "d3")),
    "DMA_TRANSPOSE": (16, ("out_d1", "out_d2", "out_d3")),
}


def _payload_bytes(name: str, fields: Mapping[str, str]) -> int | None:
    size, dimensions = _PAYLOAD_SHAPES[name]
    for key in dimensions:
        try:
            extent = int(fields[key].split(",", 1)[0].strip(), 0)
        except (KeyError, ValueError):
            return None
        if extent <= 0:
            return None
        size *= extent
    return size


def _macro_records(path: Path) -> Iterator[tuple[re.Match[str], list[str]]]:
    header = None
    lines = []
    with path.open(errors="replace") as stream:
        for line in stream:
            if line.startswith("[proc:"):
                if header:
                    yield header, lines
                header = _MACRO_HEADER_RE.match(line)
                lines = []
            elif header and line.startswith("*****") and _MACRO_SEP_RE.match(line):
                yield header, lines
                header = None
                lines = []
            elif header:
                lines.append(line)
    if header:
        yield header, lines


def parse_macro_trace(
    trace_dir: str | Path,
    *,
    symbols: Mapping[str, Any] | None = None,
    kernel_rv_base: int = 0,
    max_events_per_tile: int | None = None,
) -> MacroTraceReport:
    """Read ISIM logs once, optionally retaining only the first N events of each tile.

    Counts and logical DMA bytes always cover the full trace. Multicast commands
    count once at issue. The shapes exclude padding between strides and do not
    estimate bus transactions. Missing dimensions invalidate that command's total.
    """
    if max_events_per_tile is not None and max_events_per_tile < 0:
        raise ValueError("max_events_per_tile must be nonnegative")
    root = Path(trace_dir).expanduser().resolve()
    files = tuple(sorted(root.glob("device*/core_instr*.txt")))
    grouped: dict[int, list[MacroEvent]] = {}
    counts: dict[int, Counter[str]] = {}
    pcs: Counter[int] = Counter()
    payload: dict[str, int | None] = {}
    for path in files:
        for header, lines in _macro_records(path):
            proc, name = int(header[1]), header[2]
            tile = proc // 4
            if tile not in grouped:
                grouped[tile] = []
                counts[tile] = Counter()
            counts[tile][name] += 1
            pc = int(header[4], 16) if header[4] else None
            if pc is not None:
                pcs[pc] += 1
            retain = max_events_per_tile is None or len(grouped[tile]) < max_events_per_tile
            if not retain and name not in _PAYLOAD_SHAPES:
                continue
            # SM2SM lists output then input under the same d1/d2/d3 keys.
            # Preserve the last occurrence to measure the source payload.
            fields = {}
            for line in lines:
                key, sep, value = line.partition(":")
                if sep and key.strip() and value.strip():
                    fields[key.strip()] = value.strip()
            if name in _PAYLOAD_SHAPES:
                size = _payload_bytes(name, fields)
                previous = payload.get(name, 0)
                payload[name] = None if size is None or previous is None else previous + size
            if retain:
                grouped[tile].append(
                    MacroEvent(
                        proc=proc,
                        tile=tile,
                        name=name,
                        order=int(header[3]) if header[3] else None,
                        pc=pc,
                        device=int(header[5]) if header[5] else None,
                        indicator=_parse_indicator(fields),
                        fields=fields,
                        symbol=symbolize_pc(symbols, pc, kernel_rv_base) if pc is not None else None,
                    )
                )
    return MacroTraceReport(
        trace_dir=root,
        tile_events={tile: tuple(events) for tile, events in grouped.items()},
        tile_counts={tile: dict(counter) for tile, counter in counts.items()},
        files=files,
        pc_counts=dict(pcs),
        payload_bytes=payload,
    )


def find_macro_log_tool() -> Path | None:
    """Locate ``macro_log_tool`` from ISIM_HOME, xh2-sim build/wheel, or PATH."""
    from .isim import find_isim_lib

    candidates: list[Path] = []
    env_home = os.environ.get("ISIM_HOME", "").strip()
    if env_home:
        candidates.append(Path(env_home).expanduser().resolve() / "bin" / "macro_log_tool")
    try:
        lib_dir = find_isim_lib().parent
        candidates.extend(
            (
                lib_dir / "macro_log_tool",
                lib_dir / "bin" / "macro_log_tool",
                lib_dir.parent / "bin" / "macro_log_tool",
            )
        )
    except FileNotFoundError:
        pass
    try:
        import xh2_sim

        candidates.append(Path(xh2_sim.macro_log_tool_path()).resolve())
    except (ImportError, AttributeError, FileNotFoundError, OSError):
        pass
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    found = shutil.which("macro_log_tool")
    return Path(found) if found else None


def run_macro_log_tool(args: Sequence[str]) -> subprocess.CompletedProcess[str]:
    """Invoke ISIM's ``macro_log_tool`` CLI with explicit arguments."""
    tool = find_macro_log_tool()
    if tool is None:
        raise FileNotFoundError("Could not locate macro_log_tool; set ISIM_HOME or add it to PATH")
    return subprocess.run([str(tool), *args], capture_output=True, text=True, check=False)


__all__ = [
    "MacroEvent",
    "MacroTraceReport",
    "SymbolInfo",
    "annotate_diagnostics",
    "build_debug_symbols",
    "find_macro_log_tool",
    "inline_source_lines",
    "parse_macro_trace",
    "run_macro_log_tool",
    "symbolize_pc",
]
