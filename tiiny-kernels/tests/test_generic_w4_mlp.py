"""Tests for parameterized W4 dense MLP (Qwen3-4B and Gemma4-26B-A4B)."""

import shutil
from pathlib import Path

import pytest

from tiiny_kernels.ops.ffn.w4 import GenericW4MlpOp, W4MlpProblem, W4MlpSchedule
from tiiny_kernels.xh2.resources import SM_LIMIT


QWEN3_4B_MLP = dict(hidden_size=2560, intermediate_size=9728, activation="silu")
GEMMA4_MLP = dict(hidden_size=2816, intermediate_size=2112, activation="gelu_tanh")


@pytest.mark.parametrize("rows", [1, 16, 256])
def test_qwen3_4b_mlp_plans(rows):
    problem = W4MlpProblem(rows=rows, **QWEN3_4B_MLP)
    assert problem.core0_blocks == 19
    assert problem.core1_blocks == 19
    assert problem.tail_channels == 0
    op = GenericW4MlpOp(problem)
    assert op.plan.config.sm.high_water <= SM_LIMIT
    assert op.spec().ncore == 2
    assert [n for n, _ in op.spec().weights] == ["gate", "up", "down"]
    assert len(op.spec().workspaces) == 1


@pytest.mark.parametrize("rows", [1, 16, 256])
def test_gemma4_mlp_plans(rows):
    problem = W4MlpProblem(rows=rows, **GEMMA4_MLP)
    assert problem.core0_blocks == 3
    assert problem.core1_blocks == 3
    assert problem.tail_channels == 64
    op = GenericW4MlpOp(problem)
    assert op.plan.config.sm.high_water <= SM_LIMIT
    assert op.spec().ncore == 2
    assert [n for n, _ in op.spec().weights] == ["gate", "up", "down"]


@pytest.mark.parametrize("rows", [1, 256])
def test_gemma4_mlp_post_norm_plans(rows):
    problem = W4MlpProblem(rows=rows, fuse_norm=True, post_norm=True, add_residual=False, **GEMMA4_MLP)
    op = GenericW4MlpOp(problem)
    assert op.plan.config.sm.high_water <= SM_LIMIT
    assert op.spec().ncore == 2
    w_names = [n for n, _ in op.spec().weights]
    assert "norm_weight" in w_names and "post_norm_weight" in w_names


def test_w4_mlp_validation():
    with pytest.raises(ValueError, match="rows"):
        W4MlpProblem(rows=0, **QWEN3_4B_MLP)
    with pytest.raises(ValueError, match="hidden_size"):
        W4MlpProblem(rows=16, hidden_size=1024, intermediate_size=1024)
    with pytest.raises(ValueError, match="K-groups % 16 == 4"):
        W4MlpProblem(rows=16, hidden_size=1280, intermediate_size=1024)
    with pytest.raises(ValueError, match="exceeds 4096"):
        W4MlpProblem(rows=16, hidden_size=5120, intermediate_size=1024)
    with pytest.raises(ValueError, match="tail 64C"):
        W4MlpProblem(rows=16, hidden_size=2048, intermediate_size=1152)
    with pytest.raises(ValueError, match="stripe_blocks"):
        GenericW4MlpOp(W4MlpProblem(rows=16, **QWEN3_4B_MLP), schedule=W4MlpSchedule(stripe_blocks=5)).plan


@pytest.mark.parametrize(
    ("cfg", "rows", "fuse_norm", "add_residual", "post_norm"),
    [
        (QWEN3_4B_MLP, 1, False, False, False),
        (QWEN3_4B_MLP, 256, False, False, False),
        (QWEN3_4B_MLP, 1, True, True, False),
        (QWEN3_4B_MLP, 256, True, True, False),
        (GEMMA4_MLP, 1, False, False, False),
        (GEMMA4_MLP, 256, False, False, False),
        (GEMMA4_MLP, 1, True, True, False),
        (GEMMA4_MLP, 256, True, True, False),
        (GEMMA4_MLP, 1, True, False, True),
        (GEMMA4_MLP, 256, True, False, True),
    ],
)
def test_hdpl_compile_w4_mlp(
    tmp_path: Path, cfg: dict, rows: int, fuse_norm: bool, add_residual: bool, post_norm: bool
) -> None:
    if shutil.which("hdplc++") is None:
        pytest.skip("HDPL toolchain not configured")
    prob = W4MlpProblem(rows=rows, fuse_norm=fuse_norm, add_residual=add_residual, post_norm=post_norm, **cfg)
    assert GenericW4MlpOp(prob).plan.config.sm.high_water <= SM_LIMIT
    bundle = GenericW4MlpOp(prob).compile(tmp_path / "mlp")
    assert (bundle / "block.a").exists()


@pytest.mark.parametrize("bits", [4, 5, 6, 7, 8])
def test_w4_to_w8_mlp_plans(bits: int) -> None:
    prob = W4MlpProblem(rows=1, weight_bits=bits, **QWEN3_4B_MLP)
    op = GenericW4MlpOp(prob)
    assert op.plan.config.sm.high_water <= SM_LIMIT
    consts = {k: v for _, k, v in op.plan.config.constants}
    assert consts["WeightBits"] == f"{bits}u"
    assert all(layout.bits == bits for _, layout in op.weight_layouts)
    with pytest.raises(ValueError, match="weight_bits"):
        W4MlpProblem(rows=1, weight_bits=3, **QWEN3_4B_MLP)


@pytest.mark.parametrize(
    ("hidden", "inter", "sb", "bits"),
    [
        (2560, 512, 1, 4),
        (2560, 1024, 2, 4),
        (2560, 2560, 4, 4),
        (1536, 1024, 2, 5),
    ],
)
def test_w4_mlp_small_and_remainder_stripes(tmp_path: Path, hidden: int, inter: int, sb: int, bits: int) -> None:
    prob = W4MlpProblem(rows=1, hidden_size=hidden, intermediate_size=inter, activation="silu", weight_bits=bits)
    op = GenericW4MlpOp(prob, schedule=W4MlpSchedule(stripe_blocks=sb))
    assert op.plan.config.sm.high_water <= SM_LIMIT
    if shutil.which("hdplc++") is None:
        pytest.skip("HDPL toolchain not configured")
    bundle = op.compile(tmp_path / f"mlp_{hidden}_{inter}_{sb}_w{bits}")
    assert (bundle / "block.a").exists()
