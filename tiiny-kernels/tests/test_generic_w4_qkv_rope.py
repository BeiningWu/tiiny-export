"""Tests for fused W4 QKV + Norm + RoPE (Qwen3-4B, Qwen3-MoE, Gemma4 Sliding)."""

import shutil
from pathlib import Path

import pytest

from tiiny_kernels.ops.qkv.w4 import GenericW4QkvRopeOp, W4QkvRopeProblem
from tiiny_kernels.xh2.resources import SM_LIMIT


CFGS = [
    ("qwen3_4b", dict(context_length=4096, hidden_size=2560, num_heads=32, num_kv_heads=8, head_dim=128)),
    ("qwen3_moe", dict(context_length=4096, hidden_size=2048, num_heads=32, num_kv_heads=4, head_dim=128)),
    (
        "gemma4_sliding",
        dict(
            context_length=4096,
            hidden_size=2816,
            num_heads=16,
            num_kv_heads=8,
            head_dim=256,
            q_scale=1.0,
            v_norm=True,
        ),
    ),
]


def test_qkv_hidden_projection_step_limit():
    with pytest.raises(ValueError, match="exceeds 4096"):
        W4QkvRopeProblem(rows=1, **{**CFGS[0][1], "hidden_size": 5120})


@pytest.mark.parametrize(("name", "cfg"), CFGS)
@pytest.mark.parametrize("rows", [1, 16, 256])
def test_qkv_rope_plans(name, cfg, rows):
    op = GenericW4QkvRopeOp(W4QkvRopeProblem(rows=rows, **cfg))
    assert op.plan.config.sm.high_water <= SM_LIMIT
    assert op.spec().ncore == 2
    assert len(op.spec().outputs) == 3
    assert [n for n, _ in op.spec().weight_layouts] == ["q_proj", "k_proj", "v_proj"]


@pytest.mark.parametrize(("name", "cfg"), CFGS)
@pytest.mark.parametrize("rows", [1, 256])
def test_hdpl_compile_qkv_rope(tmp_path: Path, name: str, cfg: dict, rows: int) -> None:
    if shutil.which("hdplc++") is None:
        pytest.skip("HDPL toolchain not configured")
    bundle = GenericW4QkvRopeOp(W4QkvRopeProblem(rows=rows, **cfg)).compile(tmp_path / name)
    assert (bundle / "block.a").exists()
