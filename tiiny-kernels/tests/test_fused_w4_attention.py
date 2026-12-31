"""Tests for dual-core fused W4 whole attention (Qwen3-4B, Qwen3-MoE, Gemma4)."""

import shutil
from pathlib import Path

import pytest

from tiiny_kernels.ops.attention.fused_w4 import FusedW4AttentionOp, FusedW4AttnProblem, FusedW4AttnSchedule
from tiiny_kernels.xh2.resources import SM_LIMIT


QWEN3_4B_ATTN = dict(
    context_length=2048,
    hidden_size=2560,
    num_heads=32,
    num_kv_heads=8,
    head_dim=128,
    cache_hmfp=True,
)
QWEN3_MOE_ATTN = dict(
    context_length=2048,
    hidden_size=2048,
    num_heads=32,
    num_kv_heads=4,
    head_dim=128,
    cache_hmfp=True,
    fuse_post_norm_router=True,
    num_experts=128,
)
GEMMA4_ATTN = dict(
    context_length=2048,
    hidden_size=2816,
    num_heads=16,
    num_kv_heads=8,
    head_dim=256,
    q_scale=1.0,
    v_norm=True,
    post_attn_norm=True,
    sliding_window=1024,
)


def _const(op: FusedW4AttentionOp, name: str) -> str:
    for _, key, val in op.plan.config.constants:
        if key == name:
            return val
    raise KeyError(name)


def _slot_names(op: FusedW4AttentionOp) -> set[str]:
    return {name for name, _ in op.plan.config.slots.entries}


@pytest.mark.parametrize(("rows", "expected_seg"), [(1, "1u"), (256, "4u")])
def test_qwen3_4b_attn_plans(rows: int, expected_seg: str) -> None:
    op = FusedW4AttentionOp(FusedW4AttnProblem(rows=rows, **QWEN3_4B_ATTN))
    assert op.plan.config.sm.high_water <= SM_LIMIT
    assert op.spec().ncore == 2
    assert op.spec().writable_inputs == (1, 2, 3)
    key, value, tail = op.spec().inputs[1:4]
    assert [(p.cache_role, p.axis) for p in (key, value, tail)] == [("k", 3), ("v", 2), ("v_tail", None)]
    assert tail.dtype == "float16" and tail.shape == (1, 8, 64, 128)
    assert "VTail" in _slot_names(op)
    assert _const(op, "SegBlocks") == expected_seg
    assert len(op.spec().outputs) == 1
    assert "Output" in _slot_names(op)
    assert not ({"Normalized", "MoeHidden", "Probs"} & _slot_names(op))
    assert [n for n, _ in op.spec().weights] == [
        "input_norm",
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "q_norm",
        "k_norm",
        "cos_table",
        "sin_table",
    ]


@pytest.mark.parametrize(("rows", "expected_seg"), [(1, "1u"), (256, "4u")])
def test_qwen3_moe_fused_router_attn_plans(rows: int, expected_seg: str) -> None:
    op = FusedW4AttentionOp(FusedW4AttnProblem(rows=rows, **QWEN3_MOE_ATTN))
    assert op.plan.config.sm.high_water <= SM_LIMIT
    assert op.spec().ncore == 2
    assert _const(op, "SegBlocks") == expected_seg
    assert _const(op, "FusePostNormRouter") == "true"
    assert len(op.spec().outputs) == 3
    assert {"Output", "Normalized", "Probs"} <= _slot_names(op)
    w_names = [n for n, _ in op.spec().weights]
    assert "post_norm" in w_names and "router_proj" in w_names


def test_gemma4_attn_plans() -> None:
    op1 = FusedW4AttentionOp(FusedW4AttnProblem(rows=1, fuse_gemma4_router=True, num_experts=128, **GEMMA4_ATTN))
    assert op1.plan.config.sm.high_water <= SM_LIMIT
    assert op1.spec().ncore == 2
    assert op1.spec().writable_inputs == (1, 2)
    assert "VTail" not in _slot_names(op1)
    assert _const(op1, "SegBlocks") == "1u"
    assert _const(op1, "FuseGemma4Router") == "true"
    assert len(op1.spec().outputs) == 3
    assert {"Output", "MoeHidden", "Probs"} <= _slot_names(op1)
    w1_names = [n for n, _ in op1.spec().weights]
    assert {"post_attn_norm", "pre_ffn2_norm", "router_scale", "router_proj"} <= set(w1_names)

    op256 = FusedW4AttentionOp(FusedW4AttnProblem(rows=256, **GEMMA4_ATTN))
    assert op256.plan.config.sm.high_water <= SM_LIMIT
    assert op256.spec().ncore == 2
    assert _const(op256, "SegBlocks") == "1u"
    assert _const(op256, "FuseGemma4Router") == "false"
    assert len(op256.spec().outputs) == 1
    assert "Output" in _slot_names(op256)
    assert not ({"Normalized", "MoeHidden", "Probs"} & _slot_names(op256))
    assert "post_attn_norm" in [n for n, _ in op256.spec().weights]


def test_fused_w4_attn_validation() -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        FusedW4AttnProblem(
            rows=1,
            context_length=2048,
            hidden_size=2816,
            num_heads=16,
            num_kv_heads=8,
            head_dim=256,
            fuse_post_norm_router=True,
            fuse_gemma4_router=True,
            num_experts=128,
        )
    with pytest.raises(ValueError, match="rows == 1"):
        FusedW4AttnProblem(rows=256, fuse_gemma4_router=True, num_experts=128, **GEMMA4_ATTN)
    with pytest.raises(ValueError, match="head_dim"):
        FusedW4AttnProblem(rows=1, context_length=2048, hidden_size=2560, num_heads=32, num_kv_heads=8, head_dim=64)
    with pytest.raises(ValueError, match="rows"):
        FusedW4AttnProblem(rows=16, **QWEN3_4B_ATTN)


@pytest.mark.parametrize("rows", [1, 256])
@pytest.mark.parametrize(
    ("base", "change", "message"),
    [
        (GEMMA4_ATTN, {"cache_hmfp": True}, "FP16 KV"),
        (GEMMA4_ATTN, {"sliding_window": 0}, "positive sliding_window"),
        (QWEN3_4B_ATTN, {"sliding_window": 256}, "full causal"),
        (QWEN3_MOE_ATTN, {"num_experts": 64}, "num_experts=128"),
        (QWEN3_MOE_ATTN, {"num_experts": 256}, "num_experts=128"),
        (QWEN3_MOE_ATTN, {"hidden_size": 2560}, "hidden_size=2048"),
        (QWEN3_4B_ATTN, {"hidden_size": 5120}, "4096"),
    ],
)
def test_unsupported_attention_fails_before_codegen(rows, base, change, message):
    with pytest.raises(ValueError, match=message):
        FusedW4AttnProblem(rows=rows, **(base | change))


def test_w4_prefill_query_tiles_fit_both_mantissa_pages():
    problem = FusedW4AttnProblem(rows=256, **(GEMMA4_ATTN | {"num_kv_heads": 4}))
    assert _const(FusedW4AttentionOp(problem), "QTile") == "64u"
    for tile in (16, 128, -1):
        assert not FusedW4AttentionOp.supports(problem, FusedW4AttnSchedule(q_tile=tile))


def test_auto_query_tile_shrinks_on_capacity_only():
    problem = FusedW4AttnProblem(rows=256, **(QWEN3_4B_ATTN | {"hidden_size": 4096}))
    op = FusedW4AttentionOp(problem)
    assert op.schedule.resolve_q_tile(problem) == 32
    assert _const(op, "QTile") == "32u"
    assert op.plan.sm.high_water <= SM_LIMIT
    assert not FusedW4AttentionOp.supports(problem, FusedW4AttnSchedule(q_tile=64))
    no_fit = FusedW4AttnProblem(rows=256, **(QWEN3_4B_ATTN | {"hidden_size": 4096, "num_kv_heads": 4}))
    assert not FusedW4AttentionOp.supports(no_fit)


@pytest.mark.parametrize(
    ("cfg", "rows"),
    [
        (QWEN3_4B_ATTN, 1),
        (QWEN3_4B_ATTN, 256),
        (QWEN3_4B_ATTN | {"hidden_size": 4096}, 256),
        (QWEN3_MOE_ATTN, 1),
        (QWEN3_MOE_ATTN, 256),
        ({**GEMMA4_ATTN, "fuse_gemma4_router": True, "num_experts": 128}, 1),
        (GEMMA4_ATTN, 256),
        (GEMMA4_ATTN | {"num_kv_heads": 4}, 256),
    ],
)
def test_hdpl_compile_fused_w4_attn(tmp_path: Path, cfg: dict, rows: int) -> None:
    if shutil.which("hdplc++") is None:
        pytest.skip("HDPL toolchain not configured")
    op = FusedW4AttentionOp(FusedW4AttnProblem(rows=rows, **cfg))
    assert op.plan.config.sm.high_water <= SM_LIMIT
    bundle = op.compile(tmp_path / "fused_w4_attn")
    assert (bundle / "block.a").exists()


@pytest.mark.parametrize(("w_bits", "r_bits"), [(4, 4), (5, 5), (6, 7), (7, 6), (8, 5), (8, 8)])
def test_w4_to_w8_fused_attn_plans(w_bits: int, r_bits: int) -> None:
    op = FusedW4AttentionOp(FusedW4AttnProblem(rows=1, weight_bits=w_bits, router_weight_bits=r_bits, **QWEN3_MOE_ATTN))
    assert op.plan.config.sm.high_water <= SM_LIMIT
    assert _const(op, "WeightBits") == f"{w_bits}u"
    assert _const(op, "RouterWeightBits") == f"{r_bits}u"
    layouts = dict(op.weight_layouts)
    for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
        assert layouts[name].bits == w_bits
    assert layouts["router_proj"].bits == r_bits
    with pytest.raises(ValueError, match="router_weight_bits"):
        FusedW4AttnProblem(rows=1, weight_bits=8, router_weight_bits=9, **QWEN3_MOE_ATTN)
