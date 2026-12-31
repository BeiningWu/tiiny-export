"""Offline StreamGemm groups with tile-specific weight and RowOutput routes."""

from collections.abc import Iterator
from dataclasses import dataclass

from . import signals
from .execution import SMD, WB_BANKS, Issue, SignalRoute, Wait


BLOCK_COLUMNS = 256
STEP_DEPTH = 1024
# Tile zero issues two routed LOADs. Only tiles 2 and 3 stage the short-K mantissas.
_FULL_LOAD = SignalRoute((0,), (SMD, SMD))
_SHORT_LOAD = SignalRoute((0,), (SMD, SMD), receivers=(2, 3))


@dataclass(frozen=True)
class GemmStream:
    """Use tile 3 as the conservative static scope for Linear and fused FFN.

    Tile 3 receives short-K weights and sends every odd-tile row partition.
    Resource checks include all of those lifetimes. For trace matching, the
    routes expand the same groups into local issues and waits on tiles 0..7.
    The caller owns packed_input, slot0..2, fields, temp and the output.
    """

    output: str
    depth: int
    columns: int
    parts: int
    prefix: str = ""
    workspace: str = ""

    @property
    def name(self) -> str:
        return self.prefix + self.output

    @property
    def steps(self) -> int:
        return (self.depth + STEP_DEPTH - 1) // STEP_DEPTH

    @property
    def count(self) -> int:
        return self.columns // BLOCK_COLUMNS * self.steps

    def _slot(self, index: int) -> int:
        step = index % self.steps
        return 2 if step == 0 else step % 2

    def _fetch(self, index: int) -> Issue:
        slot = self._slot(index)
        short = slot == 2 and self.depth % STEP_DEPTH != 0
        return Issue(
            f"{self.name}.load{index}",
            "load",
            (signals.SLOT_LOAD_BASE + slot,),
            writes=(f"{self.workspace}slot{slot}",),
            routed=True,
            route=_SHORT_LOAD if short else _FULL_LOAD,
        )

    def _move(self, block: int) -> Iterator[Issue | Wait]:
        name = f"{self.name}.move{block}"
        base = tuple(signals.ROW_TRANSFER_BASE + i for i in range(4))
        # Only odd senders partition their transfers. Every tile receives all parts.
        extra_senders = (1, 3) * (self.parts - 1)
        extra = tuple(signals.ROW_TRANSFER_EXTRA + i for i in range(len(extra_senders)))
        yield Issue(
            name,
            "sm2sm",
            base + extra,
            reads=(self.workspace + "temp",),
            writes=(self.output,),
            route=SignalRoute.fanout((0, 1, 2, 3) + extra_senders),
        )
        yield Wait(name)

    def prime(self, *, first_batch: bool = False) -> Iterator[Issue]:
        if first_batch:
            yield self._fetch(0)
        yield Issue(f"{self.name}.fields", "load", (signals.PARAM_LOAD_DONE,), writes=(self.workspace + "fields",))

    def compute(self, *, first_batch: bool = False) -> Iterator[Issue | Wait]:
        name, work = self.name, self.workspace
        yield Wait(f"{name}.fields")
        if not first_batch:
            yield self._fetch(0)
        mantissa = tuple(signals.WEIGHT_STAGE_BASE + i for i in range(4))
        fields = tuple(signals.FIELD_STAGE_BASE + i for i in range(4))
        for i in range(self.count):
            block, step = divmod(i, self.steps)
            bank = WB_BANKS[i % 2]
            if i + 1 < self.count:
                yield self._fetch(i + 1)
            yield Wait(f"{name}.load{i}")
            yield Issue(
                f"{name}.stage{i}",
                "sm2wb",
                mantissa + fields,
                reads=(f"{work}slot{self._slot(i)}", work + "fields"),
                writes=(bank,),
            )
            yield Wait(f"{name}.stage{i}")
            # Stage the other WB bank while TE still owns its input bank and temp.
            if i:
                yield Wait(f"{name}.te{i - 1}")
            if block and not step:
                yield from self._move(block - 1)
            temp = (work + "temp",)
            inputs = (work + "packed_input", bank) + (temp if step else ())
            yield Issue(f"{name}.te{i}", "te", (signals.TENSOR_DONE,), reads=inputs, writes=temp)

    def drain(self) -> Iterator[Wait | Issue]:
        yield Wait(f"{self.name}.te{self.count - 1}")
        yield from self._move(self.columns // BLOCK_COLUMNS - 1)
