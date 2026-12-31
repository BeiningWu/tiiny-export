"""Two-bank streaming plan for the stand-alone gated activation."""

from collections.abc import Iterator

from ...xh2 import signals
from ...xh2.execution import ExecutionPlan, Issue, Wait
from ...xh2.linear import CORES, TILES_PER_CORE
from ...xh2.resources import SmLayout, sm_sequence


_BANKS = ("ping", "pong")
_PRODUCT_DONE = tuple(signals.VECTOR_REDUCE_BASE + lane for lane in range(4))


def _load(i: int) -> Iterator[Issue]:
    bank = _BANKS[i % 2]
    signal = signals.PIPELINE_LOAD_BASE + i % 2
    yield Issue(f"gate{i}", "load", (signal,), writes=(f"{bank}.gate",))
    yield Issue(f"up{i}", "load", (signal + 2,), writes=(f"{bank}.up",))


def _stripes(blocks: int) -> Iterator[Issue | Wait]:
    # The table transfer targets dedicated NL memory. Model only SM accesses.
    yield from _load(0)
    for i in range(blocks):
        bank = _BANKS[i % 2]
        gate, up, product = f"{bank}.gate", f"{bank}.up", f"{bank}.product"
        yield Wait(f"gate{i}")
        yield Issue(f"activate{i}", "nl", (signals.NL_ACTIVATE_DONE,), reads=(gate,), writes=(gate,))
        if i + 1 < blocks:
            yield from _load(i + 1)
        yield Wait(f"up{i}")
        yield Wait(f"activate{i}")
        # Refill either input during the previous store, but retire the store
        # before reusing the product address on the same bank.
        if i >= 2:
            yield Wait(f"store{i - 2}")
        yield Issue(f"multiply{i}", "vp", _PRODUCT_DONE, reads=(gate, up), writes=(product,))
        yield Wait(f"multiply{i}")
        yield Issue(f"store{i}", "store", (signals.INPUT_LOAD_DONE + i % 2,), reads=(product,))
    yield Wait(f"store{blocks - 2}")
    yield Wait(f"store{blocks - 1}")


def activation_plan(rows: int, width: int) -> tuple[int, int, SmLayout, ExecutionPlan]:
    """Partition eight equal tile slices into four-VP stripes of at most 448 KiB."""
    total_bytes = rows * width * 2
    # GmLine encodes a 32-bit index of 64-byte lines. Check before unrolling the event list.
    if total_bytes > (1 << 32) * 64:
        raise ValueError("SwiGLU tensor exceeds the XH2 GM address range")
    tile_bytes = total_bytes // (CORES * TILES_PER_CORE)
    blocks = 4
    while tile_bytes > blocks * 448 * 1024:
        blocks *= 2
    if tile_bytes % (blocks * 256):
        raise ValueError("Each SwiGLU stripe must contain a whole number of four-VP groups")
    stripe = tile_bytes // blocks
    streams = ((f"{bank}.{name}", stripe) for bank in _BANKS for name in ("gate", "up", "product"))
    sm = SmLayout(sm_sequence(0, ("pipeline",), *streams))
    execution = ExecutionPlan.from_layout(sm, _stripes(blocks), scope="swiglu.sm_pipeline")
    return blocks, stripe, sm, execution
