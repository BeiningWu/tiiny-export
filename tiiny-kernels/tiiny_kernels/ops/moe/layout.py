"""Per-tile SM ownership for Qwen4 experts, decode and prefill.

The down phase includes the MAC. Grouped T256 W4 can concurrently load the
next expert's Gate into slot 0 and the scale planes, all reserved through down.
The next gather waits for the MAC because its input aliases the Down output.
The number of routed invocations depends on the data.
The original w4.* SM names refer to the expanded byte-wide TE inputs in both formats.
"""

from itertools import pairwise

from ...xh2.linear import CORES, MACRO_FIELDS, MACROS, RING_SLOTS, SLOT_BYTES, TILES_PER_CORE
from ...xh2.resources import SM_LIMIT, SmAllocation, SmLayout, sm_sequence
from ...xh2.weights import WeightLayout


EXPERTS, INTERMEDIATE, HIDDEN = WeightLayout.expert("gate").logical_shape
STRIPE = 256
LOGITS = 384
INPUT_BYTES = HIDDEN // TILES_PER_CORE
OUTPUT_BYTES = 2 * INPUT_BYTES
PRODUCT_BYTES = INTERMEDIATE // TILES_PER_CORE
_HIDDEN_BYTES = 2 * PRODUCT_BYTES
_KIB = 1024
_BIAS = 256 * _KIB
_GATE = 288 * _KIB
_COMPACT_BYTES = {STRIPE: 704 * _KIB, 384: 864 * _KIB}
_RECORDS = 4 * MACROS * MACRO_FIELDS
_INPUT_FIELDS = SM_LIMIT - 96 * _KIB
_ROUTED = ("project", "pack", "down")
_SHARED = ("shared_pair", "shared_down")


def _expert(
    rows: int, *, capacity: int = STRIPE, wb_order: bool = False, pack_input: bool = False, decode: bool = False
) -> tuple[SmAllocation, ...]:
    """CompactLayout reserves fixed strides even for an expert with one live row."""
    up = _GATE + capacity * _HIDDEN_BYTES
    partial = up + capacity * _HIDDEN_BYTES
    packed_input = partial + capacity * _HIDDEN_BYTES
    output = _COMPACT_BYTES[capacity] - capacity * OUTPUT_BYTES
    exponent = HIDDEN * INTERMEDIATE // (TILES_PER_CORE * 64)
    # The last circular scale read includes one padding group per macro.
    params = 2 * exponent + MACROS * 64
    # Decode clears the WB record padding together with bias while packing the input.
    # The padding must survive the entire shared-first path until routed dispatch.
    init = ("input",) if pack_input or decode else ()
    fields_live = (*init, *_ROUTED) if wb_order else _ROUTED
    fields = ()
    if wb_order:
        # WB-order initialization clears every byte from Bias to Gate, including
        # the gap between the final circular read and the Down field records.
        params = max(params, _GATE - _RECORDS - (_BIAS + OUTPUT_BYTES + exponent))
        fields = (
            SmAllocation("w4.down_fields", _GATE - _RECORDS, _RECORDS, phases=fields_live),
            SmAllocation("w4.input_fields", _INPUT_FIELDS, _RECORDS, phases=fields_live),
        )
    return (
        *(SmAllocation(f"w4.slot{i}", i * SLOT_BYTES, SLOT_BYTES, phases=_ROUTED) for i in range(RING_SLOTS)),
        SmAllocation("w4.bias", _BIAS, OUTPUT_BYTES, phases=(*init, *_ROUTED)),
        *sm_sequence(_BIAS + OUTPUT_BYTES, fields_live, ("w4.scale", exponent), ("w4.params", params)),
        *fields,
        SmAllocation("w4.gate", _GATE, rows * _HIDDEN_BYTES, phases=("project", "pack")),
        # A deferred product occupies Up during a paired dispatch. That dispatch
        # puts the new Up in Partial, within the same reserved pair of buffers.
        SmAllocation("w4.up", up, rows * _HIDDEN_BYTES, phases=("project",)),
        SmAllocation("w4.product", up, rows * PRODUCT_BYTES, phases=("pack", "down")),
        SmAllocation("w4.partial", partial, rows * _HIDDEN_BYTES, phases=("project", "pack")),
        SmAllocation(
            "w4.input", packed_input, rows * INPUT_BYTES, phases=("input", "project") if pack_input else ("project",)
        ),
        SmAllocation("w4.output", output, rows * OUTPUT_BYTES, phases=("down",)),
    )


def _shared(
    rows: int, *, decode: bool, paired_down: bool = False, weight_phases: tuple[str, ...] = _SHARED
) -> tuple[SmAllocation, ...]:
    """Shared weights occupy expanded slots through the core join."""
    # Each core computes half the product. Paired schedules split Down by channel.
    partial = _BIAS + STRIPE * INPUT_BYTES
    gate = partial + STRIPE * _HIDDEN_BYTES
    up = gate + STRIPE * PRODUCT_BYTES
    down = up + STRIPE * PRODUCT_BYTES
    routed = down + STRIPE * OUTPUT_BYTES
    sigmoid = routed + STRIPE * OUTPUT_BYTES
    weights = sigmoid + STRIPE * 2
    staging = ()
    if not decode:
        staging = (SmAllocation("shared.input", _BIAS, rows * INPUT_BYTES, phases=_SHARED),)
    if paired_down and not decode:
        # Grouped W4 T256 keeps the routed sum in the original accumulator,
        # which overlaps the old Gate slots. Use the two spare Down slots for Gate.
        staging += sm_sequence(
            rows * OUTPUT_BYTES // CORES,
            ("shared_down",),
            ("shared.sigmoid", rows * 2 // CORES),
            ("shared.sigmoid_lines", rows * 64 // CORES),
        )
        tail = sm_sequence(
            weights + 2 * SLOT_BYTES,
            weight_phases,
            ("shared.up_weights", 2 * SLOT_BYTES),
            ("shared.down_weights", 2 * SLOT_BYTES),
            ("shared.gate_weights", 2 * SLOT_BYTES),
        )
    else:
        if not decode:
            staging += (SmAllocation("shared.sigmoid", sigmoid, rows * 2, phases=("shared_down",)),)
        tail = (
            SmAllocation(
                "shared.routed",
                routed,
                rows * OUTPUT_BYTES,
                phases=("input", *_ROUTED, *_SHARED) if decode else ("shared_down",),
            ),
            *sm_sequence(
                weights,
                weight_phases,
                ("shared.gate_weights", 2 * SLOT_BYTES),
                ("shared.up_weights", 2 * SLOT_BYTES),
                ("shared.down_weights", (2 if paired_down else 4) * SLOT_BYTES),
            ),
        )
    return (
        *staging,
        SmAllocation("shared.partial", partial, rows * _HIDDEN_BYTES, phases=("shared_pair",)),
        SmAllocation("shared.gate", gate, rows * PRODUCT_BYTES, phases=("shared_pair",)),
        SmAllocation("shared.up", up, rows * PRODUCT_BYTES, phases=("shared_pair",)),
        SmAllocation("shared.product", down, rows * PRODUCT_BYTES // CORES, phases=("shared_pair",)),
        SmAllocation("shared.down", down, rows * OUTPUT_BYTES, phases=("shared_down",)),
        *tail,
    )


def expert_layout(rows: int) -> SmLayout:
    regions = (
        SmAllocation("raw", 0, rows * OUTPUT_BYTES, phases=("input",)),
        *_expert(rows, pack_input=True),
    )
    return SmLayout(regions, completed_before=tuple(pairwise(("input", *_ROUTED))))


def _dual_fields(*, decode: bool) -> tuple[SmAllocation, ...]:
    phases = ("input", *_ROUTED) if decode else _ROUTED
    # Two consecutive WB record sets share a transpose. The last significand
    # band may read one extra group per macro, also reserved here.
    exponent = HIDDEN * INTERMEDIATE // (TILES_PER_CORE * 64)
    up_fields = SmAllocation("w4.up_fields", _INPUT_FIELDS + _RECORDS, _RECORDS, phases=phases)
    return (
        up_fields,
        *sm_sequence(
            up_fields.end,
            _ROUTED,
            ("w4.input_exponents", 2 * exponent),
            ("w4.input_significands", 4 * exponent + MACROS * 64),
        ),
    )


def decode_layout(
    rows: int, wb_order: bool, *, prefetch: bool = False, paired_down: bool = False, shared_schedule: str = "baseline"
) -> SmLayout:
    packed = 2 * 1024 * _KIB
    # With overlap, prepare finishes before either producer. Both the routing
    # scratch and shared product must be retired before reusing the routed arena.
    if shared_schedule == "overlap":
        edges = (("input", "route"), ("route", "project"), ("input", "shared_pair"), ("shared_pair", "project"))
        edges += tuple(pairwise((*_ROUTED, "shared_down")))
        weight_phases = ("route", *_ROUTED, *_SHARED)
    else:
        phases = ("route", "input", *_ROUTED, *_SHARED)
        edges = tuple(pairwise(phases))
        weight_phases = phases if shared_schedule == "prefetch" else _SHARED
    regions = (
        *sm_sequence(0, ("route",), ("logits", rows * LOGITS * 2), ("ids", rows * 64)),
        SmAllocation("raw", 0, rows * OUTPUT_BYTES, phases=("input",)),
        SmAllocation("packed", packed, rows * INPUT_BYTES, phases=("input", *_ROUTED, "shared_pair")),
        *_expert(rows, wb_order=wb_order, decode=True),
        *(_dual_fields(decode=True) if prefetch else ()),
        *_shared(rows, decode=True, paired_down=paired_down, weight_phases=weight_phases),
        SmAllocation("product", packed, rows * PRODUCT_BYTES, phases=("shared_down",)),
        SmAllocation("peer", packed + rows * INPUT_BYTES, rows * OUTPUT_BYTES, phases=("shared_down",)),
    )
    return SmLayout(regions, completed_before=edges)


def prefill_layout(
    stripes: int,
    *,
    grouped: bool,
    wb_order: bool,
    dual_fields: bool = False,
    retain: bool = False,
    balanced: bool = False,
) -> SmLayout:
    groups = min(stripes, 8)
    rows = groups * STRIPE
    page = 16 if groups == 8 else EXPERTS // CORES
    capacity = 384 if stripes > groups else STRIPE
    expert = _expert(capacity, capacity=capacity, wb_order=wb_order)
    arena_end = _COMPACT_BYTES[capacity]
    scores = ()
    if grouped:
        score_bytes = capacity * 64
        scores = (SmAllocation("scores", _BIAS - score_bytes, score_bytes, phases=_ROUTED),)
    prob = arena_end + rows * (INPUT_BYTES + OUTPUT_BYTES)
    if balanced:
        if stripes != 1 or not (grouped and wb_order and dual_fields and retain):
            raise ValueError("Balanced routing requires a single retained stripe")
        routing = sm_sequence(
            prob,
            _ROUTED,
            ("window.probs", rows * EXPERTS * 2),
            ("window.counts", EXPERTS * 2),
        )
    else:
        routing = (SmAllocation("window.probs", prob, rows * page * 2, phases=_ROUTED),)
    packed_live = (*_ROUTED, "reduce", "shared_pair") if retain else _ROUTED
    accum_live = (*_ROUTED, "reduce", *_SHARED) if retain else (*_ROUTED, "reduce")
    regions = (
        # Core 0 routes and core 1 packs, each in its own tile SM. Reserve the
        # larger staging span and check the router scratch fits it on device.
        *sm_sequence(0, ("stripe",), ("raw", STRIPE * OUTPUT_BYTES), ("packed", STRIPE * INPUT_BYTES)),
        *expert,
        *(_dual_fields(decode=False) if dual_fields else ()),
        *scores,
        SmAllocation("window.input", arena_end, rows * INPUT_BYTES, phases=packed_live),
        SmAllocation("window.accum", arena_end + rows * INPUT_BYTES, rows * OUTPUT_BYTES, phases=accum_live),
        *routing,
        SmAllocation("peer", 0, STRIPE * OUTPUT_BYTES // (CORES if retain else 1), phases=("reduce",)),
        *_shared(STRIPE, decode=False, paired_down=retain),
    )
    return SmLayout(regions, completed_before=tuple(pairwise(("stripe", *_ROUTED, "reduce", *_SHARED))))
