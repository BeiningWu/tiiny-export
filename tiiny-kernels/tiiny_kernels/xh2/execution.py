"""Issue and completion order for asynchronous XH2 command groups on one tile."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from typing import Literal, get_args

from .resources import SmLayout, SmRegion, sm_ranges
from .signals import INDICATOR_COUNT, SDK_BARRIER4_BASE


Engine = Literal["load", "store", "sm2sm", "sm2wb", "transpose", "te", "vp", "nl"]
WB_BANKS = ("wb0", "wb1")
SMS, SMD, DMS = 1, 2, 4  # Local source, destination, and remote completion returned to the source.


@dataclass(frozen=True, slots=True)
class SignalRoute:
    """Route completion IDs to the participants that must consume them.

    Sources and receivers are tile IDs within a core, or core IDs for a peer
    exchange. By default every participant waits for destination completions.
    DMS returns each completion only to its sender. For a sender-side fanout,
    each tile owns its local set of IDs, one per destination and part.
    """

    sources: tuple[int, ...]
    sync_modes: tuple[int, ...]
    cross_core: bool = False
    receivers: tuple[int, ...] = ()
    sender_parts: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if type(self.cross_core) is not bool:
            raise TypeError("Expected a boolean cross_core flag")
        count = 2 if self.cross_core else 4
        for ids in (self.sources, self.receivers):
            if not isinstance(ids, tuple) or any(type(i) is not int or not 0 <= i < count for i in ids):
                raise ValueError(f"Expected route participants in [0, {count})")
        if (
            not isinstance(self.sync_modes, tuple)
            or not self.sync_modes
            or any(type(m) is not int for m in self.sync_modes)
        ):
            raise ValueError("Expected a tuple of integer sync modes")
        if not isinstance(self.sender_parts, tuple):
            raise TypeError("Expected immutable sender part counts")
        if self.sender_parts:
            if self.cross_core or self.sources or self.sync_modes != (DMS,):
                raise ValueError("Sender fanout requires intra-core DMS with local ID ownership")
            if len(self.sender_parts) != 4 or any(
                type(n) is not int or not 1 <= n <= INDICATOR_COUNT // 4 for n in self.sender_parts
            ):
                raise ValueError("Expected a valid part count for each of four senders")
        elif not self.sources:
            raise ValueError("Expected at least one sender")
        if len(set(self.receivers)) != len(self.receivers):
            raise ValueError("Expected unique receivers")
        if self.sender_only:
            if self.receivers:
                raise ValueError("DMS is consumed only by the sender")
            return
        if any(mode not in (SMS, SMD, SMS | SMD) for mode in self.sync_modes):
            raise ValueError("Expected SMS, SMD, SMS|SMD or a single DMS for each routed command")

    @classmethod
    def fanout(cls, sources: tuple[int, ...]) -> SignalRoute:
        """Send to the other three tiles before the local self-copy."""
        return cls(sources, (SMD, SMD, SMD, SMS))

    @classmethod
    def sender_fanout(cls, parts: int = 1, *, split_senders: tuple[int, ...] = (0, 1, 2, 3)) -> SignalRoute:
        """Copy in destination order, with one local SMS and three remote DMS commands per part."""
        if (
            not isinstance(split_senders, tuple)
            or not split_senders
            or any(type(i) is not int or not 0 <= i < 4 for i in split_senders)
        ):
            raise ValueError("Expected a tuple of split senders in [0, 4)")
        counts = tuple(parts if tile in split_senders else 1 for tile in range(4))
        return cls((), (DMS,), sender_parts=counts)

    @property
    def sender_only(self) -> bool:
        return self.sync_modes == (DMS,)

    @property
    def signal_count(self) -> int:
        return 4 * max(self.sender_parts) if self.sender_parts else len(self.sources)

    def participant(self, tile: int) -> int:
        return tile // 4 if self.cross_core else tile % 4


@dataclass(frozen=True, slots=True)
class Issue:
    """A group owns its completion IDs until a wait consumes them.

    The caller chooses issue order. Every name in after requires completion, even
    when no SM byte is shared. Group internal ordering belongs to the primitive.
    Signals are the unique completion IDs in wait order. A route describes
    repeated emissions and remote completions without duplicating ownership.
    Sender-side DMS also needs a barrier before peers consume the destination.
    """

    name: str
    engine: Engine
    signals: tuple[int, ...]
    reads: tuple[str, ...] = ()
    writes: tuple[str, ...] = ()
    after: tuple[str, ...] = ()
    routed: bool = False
    route: SignalRoute | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name or self.engine not in get_args(Engine):
            raise ValueError(f"Invalid XH2 command {self.name!r} on {self.engine!r}")
        if type(self.routed) is not bool or (self.routed and self.engine != "load"):
            raise ValueError("Only a load can be declared as routed")
        ids = self.signals
        if (
            not isinstance(ids, tuple)
            or not ids
            or any(type(i) is not int or not 0 <= i < INDICATOR_COUNT for i in ids)
        ):
            raise ValueError(f"{self.name} requires completion signals in [0, {INDICATOR_COUNT})")
        if len(set(ids)) != len(ids):
            raise ValueError(f"{self.name} has duplicate completion signals")
        if self.route is not None:
            if self.engine != "sm2sm" and not self.routed:
                raise ValueError("Signal routes require SM2SM or a routed load")
            if not isinstance(self.route, SignalRoute):
                raise TypeError("Expected a SignalRoute")
            if self.route.sender_parts and self.route.signal_count != len(ids):
                raise ValueError(f"{self.name} requires four completion IDs per sender fanout part")
            if self.route.signal_count != len(ids):
                raise ValueError(f"{self.name} requires one source per completion signal")
            if self.route.sender_only and (self.engine != "sm2sm" or not self.writes):
                raise ValueError("DMS requires SM2SM with a declared remote destination")
        for names in (self.reads, self.writes, self.after):
            if not isinstance(names, tuple) or any(not isinstance(n, str) or not n for n in names):
                raise ValueError(f"{self.name} expects a tuple of names")
        if not self.reads and not self.writes:
            raise ValueError(f"{self.name} requires declared memory accesses")

    def emissions(self, tile: int) -> Iterator[tuple[int, int | None]]:
        """Yield trace-visible (indicator, sync mode) pairs in local issue order."""
        if self.route is not None:
            sender = self.route.participant(tile)
            if self.route.sender_parts:
                for index, indicator in enumerate(self.signals[: 4 * self.route.sender_parts[sender]]):
                    yield indicator, SMS if index % 4 == sender else DMS
                return
            for indicator, source in zip(self.signals, self.route.sources, strict=True):
                if sender == source:
                    for mode in self.route.sync_modes:
                        yield indicator, mode
        elif not self.routed and self.engine != "sm2wb":
            for indicator in self.signals:
                yield indicator, None

    def wait_signals(self, tile: int) -> tuple[int, ...]:
        """Return the local wait sequence for a global ISIM tile number."""
        if self.route and self.route.sender_only:
            return tuple(indicator for indicator, _ in self.emissions(tile))
        if self.route and self.route.receivers and self.route.participant(tile) not in self.route.receivers:
            return ()
        return self.signals


@dataclass(frozen=True, slots=True)
class Wait:
    """Consume the completion signals of one previously issued group."""

    name: str

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("Expected a command name to wait for")


@dataclass(frozen=True, slots=True)
class Drain:
    """RV dp_all, optionally followed by the SDK's core handshake and dp_sync.

    A handshake alone cannot drain unsynchronized commands. Neither operation
    consumes the outstanding commands' indicators.
    """

    align_core: bool = False

    def __post_init__(self) -> None:
        if type(self.align_core) is not bool:
            raise TypeError("Expected a boolean core alignment flag")

    def completes(self, issue: Issue) -> bool:
        if issue.route is not None:
            return self.align_core and not issue.route.cross_core
        return self.align_core or not issue.routed


@dataclass(frozen=True, slots=True)
class CommandBarrier:
    """Drain macro commands on four tiles or all cores. RV execution and indicator ownership continue."""

    scope: Literal["4t", "all"]

    def __post_init__(self) -> None:
        if self.scope not in ("4t", "all"):
            raise ValueError("Expected a 4t or all command barrier")

    def completes(self, issue: Issue) -> bool:
        return self.scope == "all" or issue.route is None or not issue.route.cross_core


Event = Issue | Wait | Drain | CommandBarrier


def _check_accesses(first: Issue, second: Issue, ranges: dict[str, tuple[int, int]]) -> None:
    for kind, earlier, later in (
        ("RAW", first.writes, second.reads),
        ("WAR", first.reads, second.writes),
        ("WAW", first.writes, second.writes),
    ):
        for a in earlier:
            for b in later:
                if a in WB_BANKS or b in WB_BANKS:
                    if a != b:
                        continue
                    location = a
                else:
                    start = max(ranges[a][0], ranges[b][0])
                    end = min(ranges[a][1], ranges[b][1])
                    if start >= end:
                        continue
                    location = f"SM [{start}, {end}) ({a}, {b})"
                raise ValueError(f"{kind} at {location}: wait for {first.name} before issuing {second.name}")


@dataclass(frozen=True)
class ExecutionPlan:
    """Validate a tile-local stream. Even groups on the same engine need explicit completion.

    The scope names the static resource model. Signal routes let trace matching
    select a different tile without duplicating the plan.
    SM references name byte ranges. wb0 and wb1 each cover an entire weight bank.
    A transfer across tiles must include the required peer synchronization in the
    underlying primitive. This model never infers it from a local signal.
    """

    regions: tuple[SmRegion, ...]
    events: tuple[Event, ...]
    scope: str = "tile"

    def __post_init__(self) -> None:
        if not isinstance(self.scope, str) or not self.scope:
            raise ValueError("Expected a nonempty execution scope")
        if not isinstance(self.regions, tuple) or not isinstance(self.events, tuple):
            raise TypeError("Expected immutable regions and events")
        ranges = sm_ranges(self.regions)
        if any(bank in ranges for bank in WB_BANKS):
            raise ValueError("wb0 and wb1 are reserved for the weight banks")
        for event, outstanding in self._issues():
            for buf in event.reads + event.writes:
                if buf not in ranges and buf not in WB_BANKS:
                    raise ValueError(f"{event.name} references unknown buffer {buf}")
            for previous in outstanding:
                _check_accesses(previous, event, ranges)

    @classmethod
    def from_layout(cls, layout: SmLayout, events: Iterable[Event], *, scope: str = "tile") -> ExecutionPlan:
        """Check phase lifetimes and command hazards against the same physical byte ranges."""
        layout.validate_lifetimes()
        return cls(layout.to_resource_regions(), tuple(events), scope=scope)

    def validate_layout(self, layout: SmLayout) -> None:
        """A partial command model may omit buffers but may never relocate or resize them."""
        allocated = {r.name: r for r in layout.to_resource_regions()}
        for region in self.regions:
            actual = allocated.get(region.name)
            if actual is None or (region.offset, region.size) != (actual.offset, actual.size):
                raise ValueError(f"ExecutionPlan region {region.name!r} disagrees with SmLayout")
            if region.phases and region.phases != actual.phases:
                raise ValueError(f"ExecutionPlan lifetimes for {region.name!r} disagree with SmLayout")

    def _issues(self) -> Iterator[tuple[Issue, tuple[Issue, ...]]]:
        """Track indicator ownership separately from live accesses at each issue."""
        pending: dict[str, Issue] = {}
        live: dict[str, Issue] = {}
        seen: set[str] = set()
        owners: dict[int, str] = {}
        for event in self.events:
            if isinstance(event, (Drain, CommandBarrier)):
                if isinstance(event, Drain) and event.align_core:
                    for signal in range(SDK_BARRIER4_BASE, SDK_BARRIER4_BASE + 4):
                        if signal in owners:
                            raise ValueError(f"SDK handshake reuses signal {signal} still owned by {owners[signal]}")
                live = {name: op for name, op in live.items() if not event.completes(op)}
                continue
            if isinstance(event, Wait):
                if event.name not in pending:
                    raise ValueError(f"Wait for inactive command {event.name}")
                issued = pending.pop(event.name)
                for signal in issued.signals:
                    del owners[signal]
                # A sender can reuse its input and IDs after DMS. Peers may
                # reach the consumer before the other senders have even issued.
                if event.name in live and issued.route and issued.route.sender_only:
                    live[event.name] = replace(issued, reads=())
                else:
                    live.pop(event.name, None)
                continue
            if not isinstance(event, Issue):
                raise TypeError("Expected Issue, Wait, Drain or CommandBarrier")
            if event.name in seen:
                raise ValueError(f"Duplicate command {event.name}")
            for name in event.after:
                if name not in seen or name in live:
                    raise ValueError(f"{event.name} requires completion of {name}")
            for signal in event.signals:
                if signal in owners:
                    raise ValueError(f"{event.name} reuses signal {signal} still owned by {owners[signal]}")
                owners[signal] = event.name
            yield event, tuple(live.values())
            pending[event.name] = event
            live[event.name] = event
            seen.add(event.name)
        if pending:
            raise ValueError(f"Missing waits for {', '.join(pending)}")
        if live:
            raise ValueError(f"Missing destination alignment after DMS for {', '.join(live)}")

    @classmethod
    def from_issues(
        cls, regions: SmLayout | Iterable[SmRegion], issues: Iterable[Issue], *, scope: str = "tile"
    ) -> ExecutionPlan:
        """Keep the given order. Wait just before the first dependent issue and drain at the end.

        Declare every required dependency in after. Undeclared hazards are errors.
        """
        events: list[Issue | Wait] = []
        pending: dict[str, None] = {}
        for issue in issues:
            for name in issue.after:
                if name in pending:
                    events.append(Wait(name))
                    del pending[name]
            events.append(issue)
            pending[issue.name] = None
        events.extend(Wait(name) for name in pending)
        if isinstance(regions, SmLayout):
            return cls.from_layout(regions, events, scope=scope)
        return cls(tuple(regions), tuple(events), scope=scope)

    def summary(self) -> dict:
        """Count issues with at least one outstanding group on each other engine."""
        groups: Counter[str] = Counter()
        pairs: Counter[str] = Counter()
        for event, outstanding in self._issues():
            groups[event.engine] += 1
            for engine in dict.fromkeys(op.engine for op in outstanding):
                if event.engine != engine:
                    pairs[f"{engine}->{event.engine}"] += 1
        return dict(scope=self.scope, groups=dict(groups), in_flight_at_issue=dict(pairs))

    def describe(self) -> dict:
        """Return the complete JSON-compatible schedule for inspection."""
        events = []
        for e in self.events:
            if isinstance(e, Drain):
                events.append({"barrier": "dp_all", "align_core": e.align_core})
            elif isinstance(e, CommandBarrier):
                events.append({"barrier": e.scope})
            elif isinstance(e, Wait):
                events.append(dict(wait=e.name))
            else:
                events.append(
                    dict(
                        issue=e.name,
                        engine=e.engine,
                        signals=list(e.signals),
                        reads=list(e.reads),
                        writes=list(e.writes),
                        after=list(e.after),
                        routed=e.routed,
                    )
                )
                if e.route is not None:
                    events[-1]["route"] = dict(
                        sources=list(e.route.sources),
                        sync_modes=list(e.route.sync_modes),
                        cross_core=e.route.cross_core,
                        receivers=list(e.route.receivers),
                    )
                    if e.route.sender_parts:
                        events[-1]["route"]["sender_parts"] = list(e.route.sender_parts)
        ranges = {name: list(bounds) for name, bounds in sm_ranges(self.regions).items()}
        return dict(scope=self.scope, sm_ranges=ranges, events=events)
