"""Physical storage and typed C++ configuration shared by the three FFN entries."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import pairwise

from ....spec import KernelSpec, KernelSpecV2
from ....xh2.config_gen import ConfigHeader
from ....xh2.linear import (
    BLOCK_COLUMNS,
    FIELD_DMA_LIMIT,
    RING_SLOTS,
    ROW_TRANSFER_LIMIT,
    SLOT_BYTES,
    STAGING_ROWS,
    STEP_DEPTH,
    TILES_PER_CORE,
    field_bytes,
    weight_bytes,
)
from ....xh2.resources import SM_LIMIT, SmAllocation, SmLayout, sm_sequence
from ....xh2.weights import WeightLayout
from ..activations import ActivationTable, resolve_activation


@dataclass(frozen=True)
class FusedSwiGLUProblem:
    """Logical two-core fused SwiGLU + Down projection dimensions."""

    rows: int
    hidden_size: int
    intermediate_size: int
    activation: str | ActivationTable = "silu"

    def __post_init__(self) -> None:
        if any(type(v) is not int or v <= 0 for v in (self.rows, self.hidden_size, self.intermediate_size)):
            raise ValueError("Fused SwiGLU requires 512 or 1024 rows and positive integer dimensions")
        if self.rows not in (512, 1024):
            raise ValueError("Fused SwiGLU requires 512 or 1024 rows and positive integer dimensions")
        if self.intermediate_size % 512:
            raise ValueError("Each intermediate shard must contain complete 256-column stripes")
        if any(k <= 1024 or k > 8192 or k % 1024 not in (0, 256) for k in (self.hidden_size, self.shard)):
            raise ValueError("Unsupported projection depth")
        resolve_activation(self.activation)

    @property
    def shard(self) -> int:
        return self.intermediate_size // 2

    @property
    def weight_size(self) -> int:
        return 2 * weight_bytes(self.hidden_size, self.shard) + weight_bytes(self.shard, self.hidden_size)


@dataclass(frozen=True)
class FusedSwiGLUSchedule:
    """Hardware scheduling knobs for striped Gate/Up/SiLU + Down projection."""

    stripe: int
    gate_parts: int
    down_parts: int
    exchange: str
    prefetch: str
    slots: str
    pack_vps: int | None = None
    down_stripe: int | None = None

    def __post_init__(self) -> None:
        if self.exchange not in ("SM", "GM") or self.slots not in ("Separate", "Reset", "Reuse"):
            raise ValueError("Invalid exchange or weight slot policy")
        if self.prefetch not in ("AfterGather", "BeforeGather", "BeforePack"):
            raise ValueError("Invalid Down prefetch point")
        if any(type(v) is not int or v <= 0 for v in (self.stripe, self.gate_parts, self.down_parts)):
            raise ValueError("Fused SwiGLU requires positive integer schedule dimensions")
        if self.pack_vps is not None and (type(self.pack_vps) is not int or self.pack_vps not in (2, 4)):
            raise ValueError("pack_vps must be None, 2 or 4")
        if self.down_stripe is not None and (type(self.down_stripe) is not int or self.down_stripe <= 0):
            raise ValueError("down_stripe must be None or a positive integer")


def _down_stripe(p: FusedSwiGLUProblem, s: FusedSwiGLUSchedule) -> int:
    return p.hidden_size if s.down_stripe is None else s.down_stripe


def ffn_layout(p: FusedSwiGLUProblem, s: FusedSwiGLUSchedule) -> SmLayout:
    """The packer reclaims Up. Gathered input survives all stripes of the Down projection."""
    if not isinstance(p, FusedSwiGLUProblem) or not isinstance(s, FusedSwiGLUSchedule):
        raise TypeError("expected a FusedSwiGLUProblem and a FusedSwiGLUSchedule")
    if s.stripe % 256 or p.shard % s.stripe:
        raise ValueError("Each intermediate shard must contain complete 256-column stripes")
    down_stripe = _down_stripe(p, s)
    if down_stripe % 256 or p.hidden_size % down_stripe:
        raise ValueError("Down output width must contain complete 256-column stripes")
    if down_stripe != p.hidden_size and s.exchange != "SM":
        raise ValueError("Striped Down output requires SM exchange")
    if p.rows == 1024 and s.pack_vps is not None:
        raise ValueError("1024-row FusedSwiGLU requires pack_vps=None")
    if s.slots == "Reuse" and p.shard % 1024:
        raise ValueError("Slot reuse requires full Down steps")
    for width, parts in ((s.stripe, s.gate_parts), (down_stripe, s.down_parts)):
        if parts not in (2, 4, 8) or p.rows % (4 * parts) or p.rows * width // (2 * parts) > ROW_TRANSFER_LIMIT:
            raise ValueError("Invalid row transfer partition")
    pair_input = p.rows * p.hidden_size // TILES_PER_CORE
    size = p.rows * s.stripe * 2 // TILES_PER_CORE
    temp_size = p.rows * BLOCK_COLUMNS
    pair_temp = pair_input + 2 * size
    pair_work = pair_temp + temp_size
    pair_fields = field_bytes(p.hidden_size, s.stripe)
    down_fields = field_bytes(p.shard, down_stripe)
    if max(pair_fields, down_fields) > FIELD_DMA_LIMIT:
        raise ValueError("FFN projection exceeds the field DMA limit")

    # RowReduction has two output halves and one peer half before the Down accumulator.
    half = p.rows * down_stripe // 4
    down_temp = 3 * half
    down_work = down_temp + temp_size
    ring = RING_SLOTS * SLOT_BYTES
    if s.slots == "Separate":
        slots, metadata = pair_work, pair_work + ring
        down_slots, down_metadata = down_work, down_work + ring
    else:
        metadata, slots = pair_work, pair_work + pair_fields
        down_metadata, down_slots = down_work, slots
    down_input = pair_work + ring + pair_fields
    if max(down_slots + ring, down_metadata + down_fields) > down_input:
        raise ValueError("Down workspace extends into the gathered input")
    if s.prefetch != "AfterGather" and pair_input + size + size // 2 > down_work:
        raise ValueError("Down prefetch would overwrite the live packed product")

    stages = ("input", "pair", "pack", "gather", "down", "reduce")
    first = {"BeforePack": "pack", "BeforeGather": "gather", "AfterGather": "down"}[s.prefetch]
    # A following stripe can already own prefetched weights during reduction.
    end = None if down_stripe < p.hidden_size else -1
    weights = stages[stages.index(first) : end]
    down_input_phases = stages[1:end]
    staging_bytes = STAGING_ROWS * p.hidden_size * 2 // TILES_PER_CORE
    regions = (
        SmAllocation("packed_input", 0, pair_input, phases=("input", "pair")),
        SmAllocation("input_staging", pair_input, staging_bytes, phases=("input",)),
        SmAllocation("gate", pair_input, size, phases=("pair", "pack")),
        SmAllocation("up", pair_input + size, size, phases=("pair",)),
        SmAllocation("packed", pair_input + size, size // 2, phases=("pack", "gather")),
        SmAllocation("temp", pair_temp, temp_size, phases=("pair",)),
        SmAllocation("fields", metadata, pair_fields, phases=("pair",)),
        *(SmAllocation(f"slot{i}", slots + i * SLOT_BYTES, SLOT_BYTES, phases=("pair",)) for i in range(RING_SLOTS)),
        SmAllocation("down.packed_input", down_input, p.rows * p.shard // TILES_PER_CORE, phases=down_input_phases),
        SmAllocation("down.temp", down_temp, temp_size, phases=("down",)),
        SmAllocation("down.fields", down_metadata, down_fields, phases=weights),
        *(
            SmAllocation(f"down.slot{i}", down_slots + i * SLOT_BYTES, SLOT_BYTES, phases=weights)
            for i in range(RING_SLOTS)
        ),
        SmAllocation("down", 0, 2 * half, phases=("down", "reduce")),
        SmAllocation("peer", 2 * half, half, phases=("reduce",)),
    )
    return SmLayout(regions, completed_before=tuple(pairwise(stages)))


def modulated_layout(
    p: FusedSwiGLUProblem, s: FusedSwiGLUSchedule, eps: float, mod_rows: int, group_tokens: int
) -> SmLayout:
    """Norm reuses Down input before gathering. Modulation tables survive every window."""
    if not isinstance(p, FusedSwiGLUProblem) or not isinstance(s, FusedSwiGLUSchedule):
        raise TypeError("expected a FusedSwiGLUProblem and a FusedSwiGLUSchedule")
    if p.rows != 1024:
        raise ValueError("ModulatedFusedSwiGLUOp requires 1024 rows")
    if s.exchange != "SM" or s.pack_vps is not None:
        raise ValueError("ModulatedFusedSwiGLUOp requires SM exchange and pack_vps=None")
    if not math.isfinite(eps) or not 1e-30 <= eps <= 1.0:
        raise ValueError("eps must be finite and in [1e-30, 1]")
    if type(mod_rows) is not int or mod_rows <= 0:
        raise ValueError("mod_rows must be a positive integer")
    if type(group_tokens) is not int or group_tokens != 64:
        raise ValueError("group_tokens must be 64")
    if p.rows // group_tokens > 16:
        raise ValueError("group count exceeds 16")
    sm = ffn_layout(p, s)
    tile_row_bytes = p.hidden_size // TILES_PER_CORE * 2
    partial = SmAllocation(
        "norm_partial", sm.offset("down.packed_input"), TILES_PER_CORE * STAGING_ROWS * 64, phases=("input",)
    )
    arena = sm.end("down.packed_input")
    if sm.end("input_staging") > partial.offset:
        raise ValueError("ModulatedFusedSwiGLU norm scratch overlaps PARTIAL_ADDR in down.packed_input")
    if partial.end > arena:
        raise ValueError("ModulatedFusedSwiGLU PARTIAL_ADDR exceeds down.packed_input")
    tables = (
        ("row_ids", 256),
        ("mod_gate", mod_rows * p.hidden_size * 2),
        ("norm_weight", tile_row_bytes),
        ("scale", mod_rows * tile_row_bytes),
        ("shift", mod_rows * tile_row_bytes),
    )
    end = arena + sum(size for _, size in tables)
    if end > SM_LIMIT:
        raise ValueError(f"ModulatedFusedSwiGLU SM arena ({end} B) exceeds 4 MiB")
    return SmLayout(
        (*sm.regions, partial, *sm_sequence(arena, ("kernel",), *tables)),
        completed_before=sm.completed_before,
    )


def post_layout(p: FusedSwiGLUProblem, ffn: SmLayout, *, heads: int, head_dim: int, mod_rows: int) -> SmLayout:
    """Overlap the final pack with projection setup, then release both buffers to the FFN."""
    attn_dim = heads * head_dim
    to_out_blocks = (p.hidden_size + 2 * BLOCK_COLUMNS - 1) // (2 * BLOCK_COLUMNS)
    to_out_shard = to_out_blocks * BLOCK_COLUMNS
    to_out_steps = (attn_dim + STEP_DEPTH - 1) // STEP_DEPTH
    if to_out_steps != 7 or to_out_blocks < 2:
        raise ValueError(
            f"PostAttentionOp overlapped to_out schedule requires steps == 7 and blocks >= 2 "
            f"(got steps={to_out_steps} for heads={heads}, blocks={to_out_blocks} for hidden_size={p.hidden_size})"
        )

    gate = SmAllocation("AttnGateAddr", ffn.end("shift"), mod_rows * p.hidden_size * 2)
    block_bytes = p.rows // TILES_PER_CORE * BLOCK_COLUMNS * 2
    scratch_bytes = STAGING_ROWS * attn_dim // TILES_PER_CORE * 2

    # During the last pack, Scratch1 is still in use while prime loads the fields
    # and the first residual into the former Scratch0. Slot padding survives all packs.
    to_out = ("to_out.pack", "to_out.pack_tail", "to_out.project")
    primed = to_out[1:]
    project = to_out[2:]
    scratch0 = SmAllocation("ToOutScratch0", 0, scratch_bytes, phases=to_out[:1])
    packed = SmAllocation("ToOutInput", scratch0.end, p.rows * attn_dim // TILES_PER_CORE, phases=to_out)
    out0 = SmAllocation("BlockOut0", scratch0.offset, block_bytes, phases=project)
    hid0 = SmAllocation("BlockHid0", out0.end, block_bytes, phases=primed)
    temp = SmAllocation("ToOutTemp", hid0.end, p.rows * BLOCK_COLUMNS, phases=project)
    fields = SmAllocation("ToOutFields", temp.end, field_bytes(attn_dim, to_out_shard), phases=primed)
    ring = SmAllocation("ToOutSlots", packed.end, RING_SLOTS * SLOT_BYTES, phases=to_out)
    scratch1 = SmAllocation("ToOutScratch1", ring.end, scratch_bytes, phases=to_out[:2])
    out1 = SmAllocation("BlockOut1", scratch1.offset, block_bytes, phases=project)
    hid1 = SmAllocation("BlockHid1", out1.end, block_bytes, phases=project)

    # sync_all_cores releases both ping-pong buffers before normalization.
    return SmLayout(
        (gate, scratch0, packed, out0, hid0, temp, fields, ring, scratch1, out1, hid1, *ffn.regions),
        completed_before=(*pairwise((*to_out, "input")), *ffn.completed_before),
    )


def ffn_weight_layouts(
    p: FusedSwiGLUProblem, weight_names: tuple[str, str, str] = ("gate", "up", "down")
) -> tuple[tuple[str, WeightLayout], ...]:
    """Physical ports in Gate, Up, K-sharded Down order, regardless of DSL argument names."""
    if not isinstance(weight_names, tuple) or len(weight_names) != 3 or len(set(weight_names)) != 3:
        raise ValueError("weight_names must be three distinct names for (gate, up, down)")
    gate = WeightLayout.linear(p.hidden_size, p.intermediate_size)
    down = WeightLayout.linear_k_sharded(p.intermediate_size, p.hidden_size)
    return ((weight_names[0], gate), (weight_names[1], gate), (weight_names[2], down))


def variant(p: FusedSwiGLUProblem, s: FusedSwiGLUSchedule) -> str:
    activation, _, _ = resolve_activation(p.activation)
    base = f"{s.exchange.lower()}_{s.prefetch.lower()}_{s.slots.lower()}"
    return base if activation == "silu" else f"{activation}_{base}"


def modulation_constants(mod_rows: int, group_tokens: int, eps: float) -> tuple[tuple[str, str, str], ...]:
    return (
        ("unsigned", "ModRows", f"{mod_rows}u"),
        ("unsigned", "GroupTokens", f"{group_tokens}u"),
        ("float", "Eps", f"{float(eps)}f"),
    )


def ffn_config(
    p: FusedSwiGLUProblem,
    s: FusedSwiGLUSchedule,
    spec: KernelSpec | KernelSpecV2,
    sm: SmLayout,
    *,
    filename: str,
    struct_name: str,
    inputs: tuple[str, ...],
    weights: tuple[str, ...],
    constants: tuple[tuple[str, str, str], ...] = (),
    sm_constants: tuple[tuple[str, str, str], ...] = (),
) -> ConfigHeader:
    """Resolve the final ABI once, including the packed-input and split-weight variants."""
    names = (name for name, _ in spec.weights) if isinstance(spec, KernelSpecV2) else ()
    return ConfigHeader.from_spec(
        spec,
        filename=filename,
        struct_name=struct_name,
        namespace="tiiny::ffn::gen",
        input_names=inputs,
        weight_names=dict(zip(names, weights, strict=True)),
        includes=('"schedule.h"',),
        constants=(
            ("unsigned", "Rows", f"{p.rows}u"),
            ("unsigned", "Hidden", f"{p.hidden_size}u"),
            ("unsigned", "Shard", f"{p.shard}u"),
            ("unsigned", "Stripe", f"{s.stripe}u"),
            ("unsigned", "DownStripe", f"{_down_stripe(p, s)}u"),
            ("unsigned", "GateParts", f"{s.gate_parts}u"),
            ("unsigned", "DownParts", f"{s.down_parts}u"),
            ("::tiiny::ffn::Exchange", "exchange", f"::tiiny::ffn::Exchange::{s.exchange}"),
            ("::tiiny::ffn::Prefetch", "prefetch", f"::tiiny::ffn::Prefetch::{s.prefetch}"),
            ("::tiiny::ffn::Slots", "slots", f"::tiiny::ffn::Slots::{s.slots}"),
            ("unsigned", "GateWeightBytes", f"{weight_bytes(p.hidden_size, p.shard)}u"),
            ("unsigned", "DownWeightBytes", f"{weight_bytes(p.shard, p.hidden_size)}u"),
            *constants,
        ),
        sm=sm,
        extra_constants=sm_constants,
    )
