"""Read the symbol and relocation tables of HDPL ELF64 relocatable objects."""

from __future__ import annotations

import hashlib
import struct
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path


_HEADER = struct.Struct("<16sHHIQQQIHHHHHH")
_SECTION = struct.Struct("<IIQQQQIIQQ")
_SYMBOL = struct.Struct("<IBBHQQ")
_RELA = struct.Struct("<QQq")
_REL = struct.Struct("<QQ")
_INDEX = struct.Struct("<I")

_SHT_SYMTAB = 2
_SHT_RELA = 4
_SHT_NOBITS = 8
_SHT_REL = 9
_SHT_SYMTAB_SHNDX = 18
_SHF_STRINGS = 0x20

_SHN_UNDEF = 0
_SHN_ABS = 0xFFF1
_SHN_COMMON = 0xFFF2
_SHN_XINDEX = 0xFFFF

_STB_LOCAL = 0
_STB_GLOBAL = 1
_STB_WEAK = 2
_STT_SECTION = 3
_STT_FILE = 4


@dataclass(frozen=True, slots=True)
class _Section:
    kind: int
    flags: int
    offset: int
    size: int
    link: int
    info: int
    stride: int

    def entries(self, data: bytes, record: struct.Struct) -> Iterator[tuple]:
        if self.stride < record.size or self.size % self.stride:
            raise ValueError("Invalid ELF table entry size")
        for pos in range(self.offset, self.offset + self.size, self.stride):
            yield record.unpack_from(data, pos)


@dataclass(frozen=True, slots=True)
class _Symbol:
    name: str
    binding: int
    kind: int
    section: int
    value: int
    size: int


@dataclass(frozen=True, slots=True)
class Relocation:
    offset: int
    kind: int
    target: Block | str | None  # Local object, linker symbol or absolute address.
    addend: int


@dataclass(eq=False, slots=True)
class Block:
    """One code or data span shared by every reference to the same local object."""

    size: int
    digest: str
    refs: list[Relocation] = field(default_factory=list, repr=False)
    unresolved: str = ""


@dataclass(frozen=True)
class Definition:
    kind: int
    root: Block


def _sections(data: bytes) -> list[_Section]:
    header = _HEADER.unpack_from(data)
    if not header[0].startswith(b"\x7fELF\x02\x01") or header[1] != 1:
        raise ValueError("Expected ELF64 little-endian relocatable object")
    offset, stride, count = header[6], header[11], header[12]
    if not offset or stride < _SECTION.size:
        raise ValueError("Invalid ELF section header table")
    if count == 0:
        count = _SECTION.unpack_from(data, offset)[5]
    if offset + count * stride > len(data):
        raise ValueError("Truncated ELF section header table")

    sections = []
    for i in range(count):
        _, kind, flags, _, pos, size, link, info, _, entry = _SECTION.unpack_from(data, offset + i * stride)
        if i and kind != _SHT_NOBITS and pos + size > len(data):
            raise ValueError(f"Truncated ELF section {i}")
        sections.append(_Section(kind, flags, pos, size, link, info, entry))
    return sections


def _symbols(data: bytes, sections: list[_Section], table: int) -> list[_Symbol]:
    symtab = sections[table]
    strings = sections[symtab.link]
    extended = next((s for s in sections if s.kind == _SHT_SYMTAB_SHNDX and s.link == table), None)
    indices = [n for (n,) in extended.entries(data, _INDEX)] if extended else []
    symbols = []
    for i, (name, info, _, section, value, size) in enumerate(symtab.entries(data, _SYMBOL)):
        if section == _SHN_XINDEX:
            section = indices[i]
        start = strings.offset + name
        end = data.find(b"\0", start, strings.offset + strings.size)
        if end == -1:
            raise ValueError(f"Invalid ELF symbol name at index {i}")
        symbols.append(
            _Symbol(data[start:end].decode(errors="surrogateescape"), info >> 4, info & 15, section, value, size)
        )
    return symbols


def _is_mapping_symbol(name: str) -> bool:
    return len(name) >= 2 and name[0] == "$" and name[1] in "xdta" and (len(name) == 2 or name[2] == ".")


class _Reader:
    def __init__(self, data: bytes, sections: list[_Section], table: int) -> None:
        self.data = data
        self.sections = sections
        self.symbols = _symbols(data, sections, table)
        self.starts: dict[int, list[int]] = defaultdict(list)
        self.sizes: dict[tuple[int, int], int] = {}
        for sym in self.symbols:
            if sym.kind in (_STT_SECTION, _STT_FILE) or _is_mapping_symbol(sym.name):
                continue
            self.starts[sym.section].append(sym.value)
            if sym.size:
                key = (sym.section, sym.value)
                self.sizes[key] = max(self.sizes.get(key, 0), sym.size)
        for offsets in self.starts.values():
            offsets.sort()

        self.tables: dict[int, list[_Section]] = defaultdict(list)
        for sec in sections:
            if sec.link == table and sec.kind in (_SHT_RELA, _SHT_REL):
                self.tables[sec.info].append(sec)
        self.relocs: dict[int, list[tuple[int, int, int, int]]] = {}
        self.blocks: dict[tuple[int, int, int], Block] = {}
        self.pending: list[tuple[int, int, Block]] = []

    def _relocations(self, section: int) -> list[tuple[int, int, int, int]]:
        # Read only sections reachable from weak definitions. This skips the
        # potentially large DWARF relocation tables in debug builds.
        if section not in self.relocs:
            entries = []
            for table in self.tables[section]:
                record = _RELA if table.kind == _SHT_RELA else _REL
                for offset, info, *extra in table.entries(self.data, record):
                    entries.append((offset, info & 0xFFFFFFFF, info >> 32, extra[0] if extra else 0))
            entries.sort(key=lambda r: r[:2])
            self.relocs[section] = entries
        return self.relocs[section]

    def _span_size(self, section: int, start: int) -> int:
        if size := self.sizes.get((section, start)):
            return size
        sec = self.sections[section]
        if sec.flags & _SHF_STRINGS:
            end = self.data.find(b"\0", sec.offset + start, sec.offset + sec.size)
            return end - (sec.offset + start) + 1 if end >= 0 else 0
        if sec.stride:
            return sec.stride
        offsets = self.starts[section]
        idx = bisect_right(offsets, start)
        return (offsets[idx] if idx < len(offsets) else sec.size) - start

    def _block(self, section: int, start: int, size: int) -> Block:
        sec = self.sections[section]
        size = size or self._span_size(section, start)
        key = (section, start, size)
        if key in self.blocks:
            return self.blocks[key]
        if start < 0 or size <= 0 or start + size > sec.size:
            return Block(size, "", unresolved="unknown or out-of-bounds local object")
        pos = sec.offset + start
        # Avoid copying large LUTs into fingerprints or formatting them into diagnostics.
        digest = (
            "NOBITS" if sec.kind == _SHT_NOBITS else hashlib.sha256(memoryview(self.data)[pos : pos + size]).hexdigest()
        )
        block = self.blocks[key] = Block(size, digest)
        self.pending.append((section, start, block))
        return block

    def _target(
        self, section: int, start: int, block: Block, index: int, addend: int
    ) -> tuple[Block | str | None, int]:
        if not index:
            return None, addend
        sym = self.symbols[index]
        if sym.binding != _STB_LOCAL:
            return sym.name, addend
        if sym.section == _SHN_ABS:
            return None, sym.value + addend
        if sym.section == _SHN_UNDEF or sym.section >= len(self.sections):
            block.unresolved = "undefined local relocation target"
            return None, addend

        address = sym.value + addend
        if sym.section == section and start <= address < start + block.size and not sym.size:
            # Local branch and PC-relative labels are relative to the current
            # function. Other objects can occupy the very same section.
            return block, address - start

        # A pointer into (or one past) an array can read earlier elements. Keep
        # the entire referenced object and the pointer displacement separately.
        base = sym.value
        if sym.kind == _STT_SECTION:
            offsets = self.starts[sym.section]
            idx = bisect_right(offsets, address)
            if idx:
                base = offsets[idx - 1]
            elif stride := self.sections[sym.section].stride:
                base = address - address % stride
        target = self._block(sym.section, base, sym.size)
        if not 0 <= address - base <= target.size:
            block.unresolved = "local reference outside its object"
        return target, address - base

    def inspect(self) -> tuple[set[str], dict[str, Definition]]:
        strong: set[str] = set()
        weak: dict[str, Definition] = {}
        for sym in self.symbols:
            if not sym.name or sym.section == _SHN_UNDEF or sym.kind in (_STT_SECTION, _STT_FILE):
                continue
            if sym.binding == _STB_GLOBAL:
                strong.add(sym.name)
            elif sym.binding == _STB_WEAK:
                if sym.section in (_SHN_ABS, _SHN_COMMON):
                    root = Block(sym.size, f"special-{sym.section}-{sym.value}")
                else:
                    root = self._block(sym.section, sym.value, sym.size)
                weak[sym.name] = Definition(sym.kind, root)

        # Interning spans before following their edges makes deep chains and
        # circular references finite without a recursion limit or depth cutoff.
        while self.pending:
            section, start, block = self.pending.pop()
            entries = self._relocations(section)
            for i in range(bisect_left(entries, (start,)), bisect_left(entries, (start + block.size,))):
                offset, kind, index, addend = entries[i]
                target, delta = self._target(section, start, block, index, addend)
                block.refs.append(Relocation(offset - start, kind, target, delta))
        return strong, weak


def inspect_object(path: Path) -> tuple[set[str], dict[str, Definition]]:
    """Read strong names and the local reference graph for each weak definition."""
    data = path.read_bytes()
    try:
        sections = _sections(data)
        for i, sec in enumerate(sections):
            if sec.kind == _SHT_SYMTAB:
                return _Reader(data, sections, i).inspect()
        return set(), {}
    except (struct.error, IndexError, ValueError) as exc:
        raise ValueError(f"Cannot inspect ELF object {path}: {exc}") from exc
