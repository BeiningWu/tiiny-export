"""Tests for dual-core GQA sliding-window FlashAttention (D=256)."""

import shutil
from pathlib import Path

import pytest

from tiiny_kernels.ops.attention import GqaSlidingAttentionOp, GqaSlidingProblem, GqaSlidingSchedule
from tiiny_kernels.xh2.resources import SM_LIMIT


@pytest.mark.parametrize(
    ("seq_len", "kv_len"),
    [
        (1, 1024),
        (16, 512),
        (256, 1280),
    ],
)
def test_gemma4_sliding_plans(seq_len: int, kv_len: int) -> None:
    prob = GqaSlidingProblem(seq_len=seq_len, kv_len=kv_len, num_heads=16, num_kv_heads=8, head_dim=256)
    op = GqaSlidingAttentionOp(prob)
    assert op.plan.config.sm.high_water <= SM_LIMIT
    assert op.spec().ncore == 2
    assert len(op.spec().inputs) == 4
    assert op.spec().outputs[0].shape == (1, seq_len, 16 * 256)


def test_gqa_sliding_validation() -> None:
    with pytest.raises(ValueError, match="seq_len"):
        GqaSlidingProblem(seq_len=0, kv_len=1024, num_heads=16, num_kv_heads=8)
    with pytest.raises(ValueError, match="kv_len"):
        GqaSlidingProblem(seq_len=16, kv_len=300, num_heads=16, num_kv_heads=8)
    with pytest.raises(ValueError, match="num_kv_heads"):
        GqaSlidingProblem(seq_len=16, kv_len=512, num_heads=16, num_kv_heads=3)
    with pytest.raises(ValueError, match="num_heads"):
        GqaSlidingProblem(seq_len=16, kv_len=512, num_heads=14, num_kv_heads=8)
    with pytest.raises(ValueError, match="head_dim"):
        GqaSlidingProblem(seq_len=16, kv_len=512, num_heads=16, num_kv_heads=8, head_dim=128)
    with pytest.raises(ValueError, match="divisible"):
        GqaSlidingAttentionOp(
            GqaSlidingProblem(seq_len=10, kv_len=512, num_heads=16, num_kv_heads=8),
            schedule=GqaSlidingSchedule(q_tile=4),
        ).plan


@pytest.mark.parametrize(
    ("seq_len", "kv_len"),
    [
        (1, 1024),
        (16, 512),
        (256, 1280),
    ],
)
def test_hdpl_compile_gqa_sliding(tmp_path: Path, seq_len: int, kv_len: int) -> None:
    if shutil.which("hdplc++") is None:
        pytest.skip("HDPL toolchain not configured")
    prob = GqaSlidingProblem(seq_len=seq_len, kv_len=kv_len, num_heads=16, num_kv_heads=8, head_dim=256)
    bundle = GqaSlidingAttentionOp(prob).compile(tmp_path / "gqa")
    assert (bundle / "block.a").exists()
