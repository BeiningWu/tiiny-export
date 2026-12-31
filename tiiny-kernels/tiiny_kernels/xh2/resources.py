"""Check declared byte ranges and completion dependencies within one XH2 tile."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from graphlib import TopologicalSorter
from itertools import combinations
from typing import NamedTuple

from .identifiers import check_cpp_identifier


SM_LIMIT = 4 * 1024 * 1024


class SmCapacityError(ValueError):
    """The tile is too large. Automatic schedules can retry with fewer rows."""


class SmRegion(NamedTuple):
    """One physical storage lifetime, including all phases that may still access its bytes.

    Describe readers of the same data on one region. Distinct objects, including two
    read-only weights or successive generations of a ring slot, need separate names.
    """

    name: str
    offset: int
    size: int
    phases: tuple[str, ...] = ()


class SmConflict(ValueError):
    """Conflicting allocations, their half-open intersection and one missing edge per ordering."""

    def __init__(self, first: SmRegion, second: SmRegion, missing: tuple[tuple[str, str], tuple[str, str]]):
        self.first = first
        self.second = second
        self.overlap = (max(first.offset, second.offset), min(first.offset + first.size, second.offset + second.size))
        self.missing = missing
        a, b = missing[0]
        c, d = missing[1]
        super().__init__(
            f"SM regions {first.name} and {second.name} overlap at [{self.overlap[0]}, {self.overlap[1]}). "
            f"Cannot prove {a} completed before {b} or {c} completed before {d}."
        )


def sm_ranges(regions: Iterable[SmRegion], limit: int = SM_LIMIT) -> dict[str, tuple[int, int]]:
    """Index half-open byte ranges. Phase or command completion determines which aliases are legal."""
    if type(limit) is not int or not 0 < limit <= SM_LIMIT:
        raise ValueError("Expected a positive per-tile SM limit of at most 4 MiB")
    ranges = {}
    for region in regions:
        if not isinstance(region, SmRegion):
            raise TypeError("Expected a declared SmRegion")
        name, offset, size, _ = region
        if not isinstance(name, str) or not name or name in ranges:
            raise ValueError("Expected distinct nonempty SM region names")
        if type(offset) is not int or type(size) is not int or offset < 0 or size <= 0 or offset + size > limit:
            raise ValueError(f"{name} requires a nonempty byte range within [0, {limit})")
        ranges[name] = (offset, offset + size)
    return ranges


def validate_sm(
    regions: Iterable[SmRegion],
    *,
    completed_before: Iterable[Sequence[str]] = (),
    limit: int = SM_LIMIT,
) -> None:
    """Require disjoint bytes or fully ordered lifetimes for each pair of physical objects.

    An edge (a, b) promises all accesses in a completed before b could start.
    Issue order alone gives no such guarantee. This checks declarations only.
    """
    regions = tuple(regions)
    sm_ranges(regions, limit)
    predecessors = {}
    for name, _, _, phases in regions:
        if not isinstance(phases, tuple) or not phases or any(not isinstance(p, str) or not p for p in phases):
            raise ValueError(f"{name} requires nonempty phase names")
        for phase in phases:
            predecessors.setdefault(phase, set())
    for edge in completed_before:
        if not isinstance(edge, (tuple, list)) or len(edge) != 2 or not all(isinstance(p, str) for p in edge):
            raise ValueError("Expected a pair of phase names for each completion edge")
        earlier, later = edge
        if earlier not in predecessors or later not in predecessors:
            raise ValueError(f"Unknown SM phase in completion edge {earlier} -> {later}")
        predecessors[later].add(earlier)

    completed = {}
    for phase in TopologicalSorter(predecessors).static_order():
        parents = predecessors[phase]
        completed[phase] = parents.union(*(completed[p] for p in parents))

    def missing(left, right):
        return next(((a, b) for a in left.phases for b in right.phases if a not in completed[b]), None)

    for first, second in combinations(sorted(regions, key=lambda r: (r.offset, r.name)), 2):
        if first.offset + first.size <= second.offset:
            continue
        forward, reverse = missing(first, second), missing(second, first)
        if forward and reverse:
            raise SmConflict(first, second, (forward, reverse))


@dataclass(frozen=True)
class SmAllocation:
    """One aligned span in tile-local SM. By default it stays live throughout the kernel."""

    name: str
    offset: int
    size: int
    align: int = 64
    phases: tuple[str, ...] = ("kernel",)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError("SM region names must be strings")
        for part in self.name.split("."):
            check_cpp_identifier(part, "SM region name")
        if any(type(v) is not int for v in (self.offset, self.size, self.align)):
            raise ValueError(f"SM region {self.name!r} requires integer offset, size and align")
        if self.offset < 0 or self.size < 0 or self.align <= 0:
            raise ValueError(f"SM region {self.name!r} has negative offset/size or nonpositive align")
        if self.offset % self.align:
            raise ValueError(f"SM region {self.name!r} offset {self.offset} is not {self.align}-byte aligned")
        if self.offset + self.size > SM_LIMIT:
            raise SmCapacityError(
                f"SM region {self.name!r} byte range [{self.offset}, {self.end}) exceeds {SM_LIMIT} B"
            )
        if isinstance(self.phases, str):
            raise TypeError("SM phases must be a sequence of names, not a string")
        object.__setattr__(self, "phases", tuple(self.phases))

    @property
    def end(self) -> int:
        return self.offset + self.size

    @property
    def cpp_name(self) -> str:
        """Keep dotted workspace names in execution traces, e.g. down.slot0 -> down_slot0 in C++."""
        return self.name.replace(".", "_")

    def to_resource_region(self) -> SmRegion:
        """Convert this allocation into an `xh2.resources.SmRegion`."""
        if self.size <= 0:
            raise ValueError(f"SM marker {self.name!r} has zero size and cannot convert to SmRegion")
        return SmRegion(self.name, self.offset, self.size, self.phases)


def sm_sequence(offset: int, phases: tuple[str, ...], *buffers: tuple[str, int]) -> tuple[SmAllocation, ...]:
    """Place consecutive buffers with a shared lifetime, without implicit alignment padding."""
    allocations = []
    for name, size in buffers:
        region = SmAllocation(name, offset, size, phases=phases)
        allocations.append(region)
        offset = region.end
    return tuple(allocations)


@dataclass(frozen=True)
class SmLayout:
    """One tile's allocations, phase completion edges and optional reservations from nested kernels."""

    regions: tuple[SmAllocation, ...]
    limit_bytes: int = SM_LIMIT
    completed_before: tuple[tuple[str, str], ...] = ()
    reserved: tuple[SmRegion, ...] = ()

    def __post_init__(self) -> None:
        items = tuple(self.regions)
        reserved = tuple(self.reserved)
        if type(self.limit_bytes) is not int or self.limit_bytes <= 0 or self.limit_bytes > SM_LIMIT:
            raise ValueError(f"limit_bytes must be in (0, {SM_LIMIT}], got {self.limit_bytes!r}")
        seen = set(sm_ranges(reserved, limit=self.limit_bytes))
        for region in items:
            if not isinstance(region, SmAllocation):
                raise TypeError("SmLayout regions must be SmAllocation instances")
            if region.name in seen:
                raise ValueError(f"Duplicate SM region name: {region.name!r}")
            if region.end > self.limit_bytes:
                raise ValueError(
                    f"SM region {region.name!r} end ({region.end} B) exceeds layout limit ({self.limit_bytes} B)"
                )
            seen.add(region.name)
        object.__setattr__(self, "regions", items)
        object.__setattr__(self, "completed_before", tuple(tuple(edge) for edge in self.completed_before))
        object.__setattr__(self, "reserved", reserved)

    def _get(self, name: str) -> SmAllocation:
        for region in self.regions:
            if region.name == name:
                return region
        raise KeyError(f"Unknown SM region: {name!r}")

    def offset(self, name: str) -> int:
        return self._get(name).offset

    def end(self, name: str) -> int:
        return self._get(name).end

    @property
    def high_water(self) -> int:
        return max((r.offset + r.size for r in (*self.regions, *self.reserved)), default=0)

    def to_resource_regions(self) -> tuple[SmRegion, ...]:
        """Convert all positive-size allocations to `xh2.resources.SmRegion` objects."""
        return tuple(r.to_resource_region() for r in self.regions if r.size > 0) + self.reserved

    def validate_lifetimes(self, *, completed_before: Sequence[Sequence[str]] | None = None) -> None:
        """Check the plan's completion edges, or an explicit replacement set for schedule experiments."""
        edges = self.completed_before if completed_before is None else completed_before
        validate_sm(self.to_resource_regions(), completed_before=edges, limit=self.limit_bytes)

    def check_non_overlapping(self, names: Sequence[str]) -> None:
        spans = sorted((r for r in map(self._get, names) if r.size), key=lambda r: (r.offset, r.end))
        for prev, cur in zip(spans, spans[1:]):
            if prev.end > cur.offset:
                raise ValueError(
                    f"SM regions overlap: {prev.name} [{prev.offset}, {prev.end}) "
                    f"and {cur.name} [{cur.offset}, {cur.end})"
                )

    def check_disjoint(self, names_a: Sequence[str], names_b: Sequence[str]) -> None:
        group_a = [self._get(n) for n in names_a]
        group_b = [self._get(n) for n in names_b]
        for a in group_a:
            for b in group_b:
                if max(a.offset, b.offset) < min(a.end, b.end):
                    raise ValueError(
                        f"SM regions overlap: {a.name} [{a.offset}, {a.end}) and {b.name} [{b.offset}, {b.end})"
                    )

    def describe(self) -> dict:
        """Expose the same named byte ranges and completion edges used by the verifier."""
        return dict(
            sm_bytes_per_tile=self.high_water,
            sm_limit_bytes=self.limit_bytes,
            sm_regions={
                r.name: dict(offset_bytes=r.offset, size_bytes=r.size, phases=list(r.phases))
                for r in self.to_resource_regions()
            },
            sm_completed_before=[list(edge) for edge in self.completed_before],
        )

    def to_dict(self) -> dict[str, int]:
        return {r.name: r.offset for r in self.regions}
