"""Tile-local FusedSwiGLU schedule after the initial input pack and lookup table load."""

from __future__ import annotations

from collections.abc import Iterator

from ....xh2 import signals
from ....xh2.execution import SMD, SMS, Drain, Event, ExecutionPlan, Issue, SignalRoute, Wait
from ....xh2.linear import RING_SLOTS, TILES_PER_CORE
from ....xh2.resources import SmLayout
from ....xh2.stream_gemm import GemmStream
from .plan import FusedSwiGLUProblem, FusedSwiGLUSchedule, _down_stripe


VP_DONE = tuple(signals.VECTOR_REDUCE_BASE + lane for lane in range(4))
GATHER_DONE = tuple(signals.GATHER_BASE + tile for tile in range(TILES_PER_CORE))
GATHER_ROUTE = SignalRoute.fanout(tuple(range(TILES_PER_CORE)))
PEER_DONE = (signals.REDUCE_PEER_BASE, signals.REDUCE_PEER_BASE + 1)
PEER_ROUTE = SignalRoute((0, 1), (SMS | SMD,), cross_core=True)


def _pair(prefix: str, hidden: int, s: FusedSwiGLUSchedule) -> Iterator[Issue | Wait]:
    gate = GemmStream("gate", hidden, s.stripe, s.gate_parts, prefix)
    up = GemmStream("up", hidden, s.stripe, s.gate_parts, prefix)
    yield from gate.prime()
    yield from gate.compute()
    yield from up.prime(first_batch=True)
    yield from gate.drain()
    yield Issue(prefix + "activate", "nl", (signals.NL_ACTIVATE_DONE,), reads=("gate",), writes=("gate",))
    yield from up.compute(first_batch=True)
    yield from up.drain()
    yield Wait(prefix + "activate")
    yield Issue(prefix + "multiply", "vp", VP_DONE, reads=("gate", "up"), writes=("gate",))
    yield Wait(prefix + "multiply")


def _reduce(exchange: str, prefix: str, groups: int) -> Iterator[Issue | Wait]:
    if exchange == "SM":
        yield Issue(prefix + "exchange", "sm2sm", PEER_DONE, reads=("down",), writes=("peer",), route=PEER_ROUTE)
        yield Wait(prefix + "exchange")
    else:
        yield Issue(prefix + "exchange", "store", (signals.REDUCE_PEER_DONE,), reads=("down",))
        yield Wait(prefix + "exchange")
        yield Issue(prefix + "receive", "load", (signals.REDUCE_LOAD_DONE,), writes=("peer",))
        yield Wait(prefix + "receive")
    yield Issue(prefix + "add", "vp", VP_DONE, reads=("down", "peer"), writes=("down",))
    yield Wait(prefix + "add")
    if groups:
        # After peer reduction the same half-buffer is free for residual DMA.
        yield Issue(prefix + "residual", "load", (signals.REDUCE_LOAD_DONE,), writes=("peer",))
        yield Wait(prefix + "residual")
        # run_ffn_window fences the four VP lanes after every four groups per core.
        for group in range(0, groups // 2, 4):
            name = f"{prefix}gated_add{group}"
            yield Issue(name, "vp", VP_DONE, reads=("down", "peer", "mod_gate"), writes=("down",))
            yield Wait(name)
    yield Issue(prefix + "store", "store", (signals.STORE_DONE,), reads=("down",))
    yield Wait(prefix + "store")


def _events(p: FusedSwiGLUProblem, s: FusedSwiGLUSchedule, groups: int) -> Iterator[Event]:
    down_stripe = _down_stripe(p, s)
    early = s.prefetch != "AfterGather"
    # Modulated entries use pack256C_fast on XH2 ECO2, without the SDK core drain.
    pack_vps = 4 if groups else s.pack_vps
    pack = (signals.SDK_PACK_DONE,) if pack_vps is None else tuple(signals.PACK_256C_BASE + i for i in range(pack_vps))

    def prepare_down(stream: GemmStream) -> Iterator[Issue | Wait]:
        if s.slots != "Reuse":
            for i in range(RING_SLOTS):
                yield Issue(f"zero{i}", "load", (signals.PARAM_LOAD_DONE,), writes=(f"down.slot{i}",))
                yield Wait(f"zero{i}")
        yield from stream.prime(first_batch=early)

    down_stripes = p.hidden_size // down_stripe
    down = tuple(
        GemmStream(
            "down",
            p.shard,
            down_stripe,
            s.down_parts,
            prefix="" if down_stripes == 1 else f"stripe{d}.",
            workspace="down.",
        )
        for d in range(down_stripes)
    )
    stripes = p.shard // s.stripe
    for i in range(stripes):
        prefix = f"stripe{i}."
        yield from _pair(prefix, p.hidden_size, s)
        if i + 1 == stripes and s.prefetch == "BeforePack":
            yield from prepare_down(down[0])
        yield Issue(prefix + "pack", "vp", pack, reads=("gate",), writes=("packed",))
        yield Wait(prefix + "pack")
        # feature::sync drains BeforePack DMA, but Down still owns the completion IDs.
        if not groups:
            yield Drain(align_core=True)
        if i + 1 == stripes and s.prefetch == "BeforeGather":
            yield from prepare_down(down[0])
        yield Issue(
            prefix + "gather",
            "sm2sm",
            GATHER_DONE,
            reads=("packed",),
            writes=("down.packed_input",),
            route=GATHER_ROUTE,
        )
        yield Wait(prefix + "gather")
    if not early:
        yield from prepare_down(down[0])
    for d, stream in enumerate(down):
        if d and not groups:
            yield from stream.prime()
        yield from stream.compute(first_batch=early if d == 0 else bool(groups))
        if groups and d + 1 < down_stripes:
            # Modulated entries prefetch the next stripe while this TE is outstanding.
            yield from down[d + 1].prime(first_batch=True)
        yield from stream.drain()
        yield from _reduce(s.exchange, stream.prefix, groups)
        if groups or down_stripes > 1:
            yield Drain(align_core=True)


def plan_ffn(
    p: FusedSwiGLUProblem,
    s: FusedSwiGLUSchedule,
    sm: SmLayout,
    *,
    scope: str = "fused_swiglu.project_store.tile3",
    group_tokens: int | None = None,
) -> ExecutionPlan:
    """Model one projection-through-store window, after input packing and table loads."""
    groups = p.rows // group_tokens if group_tokens is not None else 0
    return ExecutionPlan.from_layout(sm, _events(p, s, groups), scope=scope)
