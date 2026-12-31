"""Tests for parameterized W4 MoE (Qwen3-30B-A3B and Gemma4-26B-A4B)."""

import shutil
from pathlib import Path

import pytest

from tiiny_kernels.ops.moe.generic import GenericExpertOp, GenericMoEOp, MoEProblem, MoESchedule
from tiiny_kernels.xh2.resources import SM_LIMIT


QWEN3_MOE = dict(hidden_size=2048, intermediate_size=768, num_experts=128, top_k=8, activation="silu")
GEMMA4_MOE = dict(
    hidden_size=2816,
    intermediate_size=704,
    num_experts=128,
    top_k=8,
    activation="gelu_tanh",
    norm_topk_prob=True,
    expert_scale=True,
)


@pytest.mark.parametrize("rows", [1, 16, 32, 256])
def test_qwen3_moe_plans(rows):
    problem = MoEProblem(rows=rows, **QWEN3_MOE)
    assert problem.padded_intermediate == 768
    assert problem.gate_k_groups == 32
    assert problem.down_k_groups == 12
    assert problem.down_k_pad_groups == 12
    assert problem.gate_n_blocks == 3
    assert problem.down_n_blocks == 8

    expert = GenericExpertOp(problem, expert_id=7)
    assert expert.plan.config.sm.high_water <= SM_LIMIT
    assert expert.spec().ncore == 1
    assert len(expert.spec().weights) == 3

    routed = GenericMoEOp(problem)
    assert routed.plan.config.sm.high_water <= SM_LIMIT
    assert routed.spec().ncore == 2
    assert [name for name, _ in routed.spec().weights] == ["gate", "up", "down"]
    assert len(routed.spec().workspaces) == 1
    assert routed.spec().lut_header is not None


@pytest.mark.parametrize("rows", [1, 16, 32, 256])
def test_gemma4_moe_plans(rows):
    problem = MoEProblem(rows=rows, **GEMMA4_MOE)
    assert problem.padded_intermediate == 768
    assert problem.gate_k_groups == 44
    assert problem.down_k_groups == 11
    assert problem.down_k_pad_groups == 12
    assert problem.gate_n_blocks == 3
    assert problem.down_n_blocks == 11

    gate, _, down = problem.weight_layouts
    assert gate.segments != down.segments

    expert = GenericExpertOp(problem, expert_id=3)
    header = expert.plan.config.render()
    assert "GateMantissaStride" in header
    assert "DownMantissaStride" in header
    assert expert.plan.config.sm.high_water <= SM_LIMIT

    routed = GenericMoEOp(problem)
    assert routed.plan.config.sm.high_water <= SM_LIMIT
    assert [name for name, _ in routed.spec().weights] == ["gate", "up", "down", "expert_scale"]
    assert "HasExpertScale = true" in routed.plan.config.render()


def test_problem_validation_rejects_invalid():
    with pytest.raises(ValueError, match="rows"):
        MoEProblem(rows=0, **QWEN3_MOE)
    with pytest.raises(ValueError, match="rows"):
        MoEProblem(rows=257, **QWEN3_MOE)
    with pytest.raises(ValueError, match="hidden_size"):
        MoEProblem(rows=16, hidden_size=1024, intermediate_size=512, num_experts=128)
    with pytest.raises(ValueError, match="multiple of 256"):
        MoEProblem(rows=16, hidden_size=2048, intermediate_size=576, num_experts=128)
    with pytest.raises(ValueError, match="activation"):
        MoEProblem(rows=16, hidden_size=2048, intermediate_size=768, num_experts=128, activation="unknown")
    with pytest.raises(ValueError, match="top_k"):
        MoEProblem(rows=16, hidden_size=2048, intermediate_size=768, num_experts=128, top_k=57)
    with pytest.raises(ValueError, match="single-expert capacity"):
        GenericExpertOp(MoEProblem(rows=16, **QWEN3_MOE), expert_id=0, schedule=MoESchedule(capacity=8)).plan
    with pytest.raises(ValueError, match="expert_id"):
        GenericExpertOp(MoEProblem(rows=16, **QWEN3_MOE), expert_id=128).plan
    with pytest.raises(ValueError, match="down_k_groups >= 10"):
        MoEProblem(rows=16, hidden_size=2048, intermediate_size=512, num_experts=128)
    with pytest.raises(ValueError, match="K-groups % 16 == 4"):
        MoEProblem(rows=16, hidden_size=1280, intermediate_size=768, num_experts=128)
    with pytest.raises(ValueError, match="multiple of 32"):
        GenericMoEOp(MoEProblem(rows=1, hidden_size=2048, intermediate_size=768, num_experts=16, top_k=4)).plan
    # GenericExpertOp still supports smaller even num_experts >= 2.
    assert (
        GenericExpertOp(
            MoEProblem(rows=1, hidden_size=2048, intermediate_size=768, num_experts=16, top_k=4), expert_id=0
        ).plan.spec.ncore
        == 1
    )


def test_routed_topk_fits_one_value_and_one_index_line():
    assert GenericMoEOp(MoEProblem(1, 2048, 768, 128, top_k=32)).build()
    for top_k in (33, 56):
        problem = MoEProblem(1, 2048, 768, 128, top_k=top_k)
        assert not GenericMoEOp.supports(problem)
        with pytest.raises(ValueError, match="top_k <= 32"):
            GenericMoEOp(problem)
        assert GenericExpertOp(problem, expert_id=0).build()


@pytest.mark.parametrize(
    ("hidden", "intermediate"),
    [(5120, 768), (2048, 5120), (2048, 1216), (2048, 1280), (2048, 960)],
)
def test_reject_unsupported_projection_steps(hidden, intermediate):
    with pytest.raises(ValueError, match="hidden_size" if hidden > 4096 else "intermediate_size"):
        MoEProblem(1, hidden, intermediate, 128)


@pytest.mark.parametrize("intermediate", [704, 768, 1024, 1536, 4096])
def test_supported_projection_steps(intermediate):
    # 1536's 24 K-groups split into 12+12. 4096 is the four-step limit.
    assert GenericMoEOp(MoEProblem(1, 2048, intermediate, 128)).build()


def _has_hdpl() -> bool:
    return shutil.which("hdplc++") is not None


@pytest.mark.parametrize(
    ("cfg", "rows"),
    [
        (QWEN3_MOE, 1),
        (QWEN3_MOE, 256),
        (GEMMA4_MOE, 1),
        (GEMMA4_MOE, 256),
    ],
)
def test_hdpl_compile_generic_moe(tmp_path: Path, cfg: dict, rows: int) -> None:
    if not _has_hdpl():
        pytest.skip("HDPL toolchain not configured")
    problem = MoEProblem(rows=rows, **cfg)
    expert_bundle = GenericExpertOp(problem, expert_id=0).compile(tmp_path / "exp")
    assert (expert_bundle / "block.a").exists()
    routed_bundle = GenericMoEOp(problem).compile(tmp_path / "rt")
    assert (routed_bundle / "block.a").exists()
