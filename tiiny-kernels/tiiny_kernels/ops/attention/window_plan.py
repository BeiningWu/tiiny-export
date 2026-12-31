"""Tile-local storage and separate entry/block specializations for Q384/Q128 attention."""

from __future__ import annotations

from dataclasses import replace
from functools import cache
from pathlib import Path

from ...kernel_op import KernelPlan
from ...recipe import Kernel
from ...spec import KernelSpec
from ...xh2.config_gen import ConfigHeader
from ...xh2.resources import SmAllocation, SmLayout, sm_sequence
from .profile import MAX_CAPACITY, Q384_PROFILE, exponent_table, validate_geometry


def window_scratch() -> tuple[SmAllocation, ...]:
    """Fixed byte ranges for the 384 x 1024 score, probability and exchange primitives."""
    matrix = 384 * 1024 * 2
    return (
        *sm_sequence(0, ("kernel",), ("Matrix", matrix), ("Score", matrix), ("Exchange", matrix // 2)),
        SmAllocation("Softmax", 0x2D800 * 16, 4 * 0x600 * 16),
    )


def mask_scratch(capacity: int) -> SmAllocation:
    """scanMaskRange loads all FP16 mask blocks at SM offset zero before scanning them."""
    return SmAllocation("MaskScan", 0, 2 * capacity, phases=("scan_mask",))


@cache
def window_layout(*, split_kv: bool, scan_capacity: int = 0) -> SmLayout:
    """Reserve the complete callback ABI, including the second live query and output.

    Q128 uses the first window's buffers. The two Q384 roles share the matrix,
    exchange and softmax scratch, keeping their packed queries and online state
    separate. The left role stages K/V for both, including all four heads for MHA.
    """
    matrix, score, exchange, softmax = window_scratch()
    output = 4 * 384 * 64
    state = 2 * 2 * 0x600 * 16  # ping/pong max and sum
    key = 4 * 2048 * 16
    # The solo first-block K transfer drains before V is gathered into its bytes.
    # After probability packing the deferred PV update reuses matrix scratch.
    regions = (
        replace(matrix, phases=("probability",)),
        score,
        exchange,
        softmax,
        SmAllocation("DeltaOutput", 0x02000 * 16, output, phases=("update",)),
        SmAllocation("Transpose", 0x04000 * 16, output, phases=("update",)),
        SmAllocation("Broadcast", exchange.end, 4 * 96 * 16),
        *sm_sequence(
            0x1E200 * 16,
            ("kernel",),
            ("StagedValue", 4 * 6 * 768 * 16),
            ("StagedKeyTail", 5 * 768 * 16),
            ("PairedMask", 1024 * 2),
        ),
        *sm_sequence(0x24000 * 16, ("kernel",), ("Key", key), ("StagedKey", 10 * 768 * 16)),
        SmAllocation("FirstKey", 0x28000 * 16, key, phases=("first_key",)),
        SmAllocation("GatheredValue", 0x28000 * 16, 4 * 4096 * 16, phases=("gather",)),
        SmAllocation("FirstState", 0x2C000 * 16, state),
        SmAllocation("Value", softmax.end, 4 * 1024 * 128 // 4),
        *sm_sequence(
            0x32000 * 16,
            ("kernel",),
            ("FirstOutput", output),
            ("Query", output),
            ("FirstQuery", output // 2),
        ),
        SmAllocation("SecondOutput", 0x36000 * 16, output),
        SmAllocation("SecondQuery", 0x39000 * 16, output // 2),
        SmAllocation("SecondState", 0x3A000 * 16, state),
    )
    completed = (("first_key", "gather"), ("probability", "update"))
    if scan_capacity:
        regions += (mask_scratch(scan_capacity),)
        completed += (("scan_mask", "probability"),)
    if split_kv:
        # A global barrier drains the tail store before the first mask DMA.
        regions += (SmAllocation("ZeroTail", 0, 128 * 64, phases=("tail_zero",)),)
        completed += (("tail_zero", "scan_mask" if scan_capacity else "probability"),)
    return SmLayout(regions, completed_before=completed)


def support_config(*, capacity: int, split_kv: bool = False, gqa_group: int = 1) -> ConfigHeader:
    """Block callbacks get only the address information not supplied in their private slots."""
    validate_geometry(8, capacity, max_capacity=MAX_CAPACITY)
    if type(gqa_group) is not int or gqa_group not in ((1, 4) if split_kv else (1,)):
        raise ValueError("Only split-KV blocks support GQA group 4")
    # Split-KV callbacks read strides from the entry. Their objects can be shared
    # across all capacities, including different prefix and current segment sizes.
    field = ("unsigned", "GqaGroup", f"{gqa_group}u") if split_kv else ("unsigned", "Capacity", f"{capacity}u")
    return ConfigHeader(
        filename="window_config_gen.h",
        namespace="tiled",
        struct_name="WindowConfig",
        role_isolated=True,
        constants=(field,),
        sm=window_layout(split_kv=split_kv),
    )


def validate_score_scale(score_scale: float) -> None:
    """Reject constants that would become zero or infinity in the generated FP32 router."""
    smallest = float.fromhex("0x1p-149")
    largest = float.fromhex("0x1.fffffep127")
    if type(score_scale) not in (int, float) or not smallest <= score_scale <= largest:
        raise ValueError("score_scale must be a positive, finite float32 value")


def window_plan(
    spec: KernelSpec,
    *,
    variant: str,
    short_tail: bool,
    single: bool = False,
    rectangular: bool = False,
    split_kv: bool = False,
    trim_mask_tail: bool = False,
    skip_prefix_tail_zero: bool = False,
    sparse: bool = False,
    score_scale: float = 1.0,
) -> KernelPlan:
    """Derive the named entry ABI and typed geometry from the validated logical ports."""
    for name, flag in (
        ("short_tail", short_tail),
        ("single", single),
        ("trim_mask_tail", trim_mask_tail),
        ("skip_prefix_tail_zero", skip_prefix_tail_zero),
    ):
        if type(flag) is not bool:
            raise TypeError(f"{name} must be a bool")
    query, key = spec.inputs[:2]
    capacity = spec.inputs[3 if split_kv else 1].shape[2]
    constants = [
        ("unsigned", "Heads", f"{query.shape[1]}u"),
        ("unsigned", "QCapacity", f"{query.shape[2]}u"),
        ("unsigned", "Capacity", f"{capacity}u"),
        ("bool", "ShortTail", str(short_tail).lower()),
    ]
    defines = []
    if split_kv:
        # The last dense MHA group can slide back. This would mix KV heads
        # under GQA4, and sparse groups own one routing row per four heads.
        if (sparse or query.shape[1] != key.shape[1]) and query.shape[1] % 8:
            raise ValueError("split-KV sparse and GQA4 attention require heads to be a multiple of 8")
        inputs = (
            "Query",
            "PrefixKey",
            "PrefixValue",
            "CurKey",
            "CurValue",
            "Mask",
            "QueryLength",
            "PastLength",
            "CurLength",
        )
        constants.extend(
            (
                ("unsigned", "KvHeads", f"{key.shape[1]}u"),
                ("unsigned", "PrefixCapacity", f"{key.shape[2]}u"),
                ("bool", "SkipPrefixTailZero", str(skip_prefix_tail_zero).lower()),
            )
        )
        defines.append(("SPLIT_KV", "1"))
    else:
        inputs = ("Query", "Key", "Value", "Mask", "QueryLength")
        if single:
            inputs = (*inputs[:4], "Blocks", "ZeroMask")
        elif rectangular:
            inputs += ("KvLength",)
            defines.append(("RECTANGULAR", "1"))
    if not sparse:
        defines.append(("SINGLE_WINDOW", str(int(single))))
        if not split_kv and capacity > Q384_PROFILE.capacity:
            defines.append(("WIDE_MASK", "1"))
        if trim_mask_tail:
            defines.append(("TRIM_MASK_TAIL", "1"))
    else:
        validate_score_scale(score_scale)
        inputs += ("Scores", "RequestedP")
        constants.extend(
            (
                ("float", "ScoreScale", f"{float(score_scale)!r}f"),
                ("bool", "RequestedPFp16", str(spec.inputs[-1].dtype == "float16").lower()),
            )
        )
    # The single-window benchmark takes a caller-supplied bitset. In split-KV,
    # prefix and current masks are scanned sequentially into the same buffer.
    scan_capacity = 0 if single else max(capacity, key.shape[2])
    config = ConfigHeader.from_spec(
        spec,
        filename="window_config_gen.h",
        namespace="tiled",
        struct_name="WindowConfig",
        sm=window_layout(split_kv=split_kv, scan_capacity=scan_capacity),
        input_names=inputs,
        constants=tuple(constants),
    )
    return KernelPlan(spec, variant=variant, config=config, defines=tuple(defines))


def build_window(plan: KernelPlan, source: Path, *, split_kv: bool = False) -> Kernel:
    """Build one entry and share the same capacity/GQA-specific block library across operators."""
    from .tiled.archive import tiled_units

    inputs = plan.spec.inputs
    capacity = inputs[3 if split_kv else 1].shape[2]
    gqa_group = inputs[0].shape[1] // inputs[1].shape[1]
    return plan.from_file(
        source,
        lut=exponent_table(),
        units=tiled_units(capacity=capacity, split_kv=split_kv, gqa_group=gqa_group),
        include_dirs=(source.parent.parent / "tiled",),
        op_kind="attention",
    )
