"""Prefix helper plans, scratch reuse, dynamic tails and GQA replication."""

from __future__ import annotations

import ctypes
from pathlib import Path

import pytest

from tiiny_kernels import PlannedKernelOp
from tiiny_kernels.ops.attention.prefix import PrefixKMeanFp16Op, PrefixPackFp16Op, SplitMaskPrepareOp
from tiiny_kernels.xh2.resources import SmConflict


@pytest.mark.parametrize("axis,mid_bytes", [(3, 8192), (2, 16384)])
def test_prefix_pack_scratch(axis, mid_bytes):
    op = PrefixPackFp16Op(axis=axis)
    sm = op.sm_layout
    assert sm.high_water == 90112
    assert sm.offset("ZeroSeed") == sm.offset("Input0")
    assert sm.end("Mid0") - sm.offset("Mid0") == mid_bytes
    with pytest.raises(SmConflict):
        sm.validate_lifetimes(completed_before=())


@pytest.mark.parametrize(
    "op,sm_bytes",
    [(PrefixPackFp16Op(), 90112), (PrefixKMeanFp16Op(), 16448), (SplitMaskPrepareOp(), 0)],
)
def test_prefix_plan(op, sm_bytes):
    assert isinstance(op, PlannedKernelOp)
    recipe = op.build()
    assert recipe.spec == op.plan.spec
    assert recipe.sm_layout.high_water == sm_bytes
    assert not recipe.defines
    assert f"{op.name}_config_gen.h" in dict(recipe.generated_headers)
    assert "TK_KERNEL()" in recipe.source
    assert "CppInclude.h" not in recipe.source


def test_prefix_limits():
    assert PrefixPackFp16Op.supports(out_capacity=(1 << 26) - 1024)
    assert not PrefixPackFp16Op.supports(out_capacity=1 << 26)
    assert not PrefixPackFp16Op.supports(axis=3.0)
    assert not PrefixKMeanFp16Op.supports(out_capacity=1 << 31)
    assert not SplitMaskPrepareOp.supports(prefix_aligned=(1 << 31) - 1024, cur_aligned=1024)


@pytest.fixture
def run_prefix(tmp_path):
    from tiiny_kernels.xh2 import SimOptions, find_isim_lib, sdk, simulate
    from tiiny_kernels.xh2.isim_runtime import library_info

    try:
        _, features = library_info(ctypes.CDLL(str(find_isim_lib())))
        compiler = Path(sdk.tool_path("hdplc++"))
    except (OSError, RuntimeError, ImportError):
        pytest.skip("Requires HDPL and diagnostic ISIM")
    if not compiler.is_file() or "check_sm_hazard" not in features:
        pytest.skip("Requires HDPL and diagnostic ISIM")
    np = pytest.importorskip("numpy")

    def run(op, x, *lengths):
        args = (x, *(np.array([length], dtype=np.int32) for length in lengths))
        result = simulate(op, args, cache=tmp_path, options=SimOptions(check_sm_hazard=2, timeout_ms=120000))
        assert result.returncode == 0, result.format_report()
        return result.outputs[0]

    return run


@pytest.mark.parametrize("axis", [2, 3])
def test_prefix_pack_partial_group(run_prefix, axis):
    import numpy as np

    op = PrefixPackFp16Op(2, 4, 1024, 1024, axis)
    x = np.random.default_rng(826).standard_normal(op.spec().inputs[0].shape).astype(np.float16)
    packed = run_prefix(op, x, 641)
    # Arbitrary data beyond past_len must not leak into a partially packed group.
    x[:, :, 641:] = 0
    np.testing.assert_array_equal(packed, run_prefix(op, x, 641))
    np.testing.assert_array_equal(packed[:, :, :768], run_prefix(op, x, 1024)[:, :, :768])
    np.testing.assert_array_equal(packed[:, ::2], packed[:, 1::2])
    assert np.any(packed[:, 0] != packed[:, 2])


def test_prefix_mean_partial_group(run_prefix):
    import numpy as np

    op = PrefixKMeanFp16Op(2, 1152, 2048)
    x = np.random.default_rng(826).standard_normal(op.spec().inputs[0].shape).astype(np.float16)
    actual = run_prefix(op, x, 1095)
    ref = np.stack([x[:, :, :1024].mean(2, dtype=np.float32), x[:, :, 1024:1095].mean(2, dtype=np.float32)], axis=2)
    assert np.linalg.norm(actual - ref) / np.linalg.norm(ref) < 0.01


def test_split_mask_padding(run_prefix):
    import numpy as np

    op = SplitMaskPrepareOp(1152, 1024, 1024)
    x = np.random.default_rng(826).standard_normal(op.spec().inputs[0].shape).astype(np.float16)
    actual = run_prefix(op, x, 269, 701)
    ref = np.full(op.spec().output.shape, np.finfo(np.float16).min, dtype=np.float16)
    ref[..., :269] = x[..., :269]
    ref[..., 1024 : 1024 + 701] = x[..., 269 : 269 + 701]
    np.testing.assert_array_equal(actual, ref)
