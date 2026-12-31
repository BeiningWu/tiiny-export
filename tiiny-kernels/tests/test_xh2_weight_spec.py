"""Logical weights, XH2 layout selection and compatibility with Craft SSFP planes."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tiiny_kernels.weights import SSFP, WeightSpec
from tiiny_kernels.xh2.linear import LinearLayout, weight_bytes
from tiiny_kernels.xh2.weights import WeightLayout, pack_logical_weight, pack_weights, unpack_weights


def test_weights_are_plannable_without_frontends_or_numpy(tmp_path):
    source = """
import sys
sys.path.insert(0, sys.argv[1])
from tiiny_kernels.weights import WeightSpec
from tiiny_kernels.xh2.weights import WeightLayout, packer_version

spec = WeightSpec.linear(2048, 512)
assert WeightLayout.from_spec(spec).weight_spec == spec
assert len(packer_version()) == 64
assert not {'numpy', 'tiiny_ir', 'tiiny_craft', 'mlir_hmcc', 'tiiny_kernels.ops'} & sys.modules.keys()
"""
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, "-I", "-S", "-c", source, str(root)], cwd=tmp_path, check=True)


def test_logical_weight_is_independent_of_sharding_and_padding():
    spec = WeightSpec.linear(2048, 512)
    assert spec.shape == (512, 2048)
    assert spec.kind == "linear" and spec.quant == SSFP(8)
    assert spec.mantissa_shape == (32, 64, 512) and spec.scale_shape == (32, 1, 512)
    assert json.loads(json.dumps(spec.to_dict())) == spec.to_dict()
    assert spec.to_dict()["quant"]["group_axis"] == -1
    standard = WeightLayout.from_spec(spec)
    shared = WeightLayout.from_spec(spec, role="shared_gate")
    assert shared.weight_spec == standard.weight_spec == spec
    assert standard.nbytes == 1196032 and shared.nbytes == 1122304
    assert standard.fingerprint != shared.fingerprint
    for layout in (
        WeightLayout.linear_padded(2048, 768),
        WeightLayout.linear_k_sharded(2560, 512),
        WeightLayout.shared("down"),
        WeightLayout.expert("gate"),
        WeightLayout.expert("down", wb_order=True),
    ):
        assert WeightLayout.from_spec(layout.weight_spec, role=layout.role, wb_order=layout.wb_order) == layout
    down = WeightSpec("experts", (256, 2048, 512), SSFP(4))
    assert down.experts == 256 and down == WeightLayout.expert("down").weight_spec
    with pytest.raises(ValueError, match="expert tables"):
        pack_logical_weight(WeightLayout.expert("down"), np.empty(0))


def test_no_implicit_requantization_or_role_inference():
    for bits in (4, 5, 6, 7):
        with pytest.raises(ValueError, match=f"Unsupported SSFP{bits}.*expected SSFP8"):
            WeightLayout.from_spec(WeightSpec.linear(2048, 512, bits=bits))
    for bits in (5, 6, 7):
        with pytest.raises(ValueError, match="expected SSFP4 or SSFP8"):
            WeightLayout.from_spec(WeightSpec("linear", (2048, 512), SSFP(bits)), role="shared_down")
    for bits in (4, 5, 6, 7, 8):
        expert_spec = WeightSpec("experts", (256, 2048, 512), SSFP(bits))
        assert WeightLayout.from_spec(expert_spec, role="down").weight_spec == expert_spec
        linear_spec = WeightSpec.linear(2048, 512, bits=bits)
        assert WeightLayout.from_spec(linear_spec, role="linear_w4").weight_spec == linear_spec
    for bits in (True, 3, 9, 8.0):
        with pytest.raises(ValueError, match="bit width"):
            SSFP(bits)
    with pytest.raises(ValueError, match="K divisible"):
        WeightSpec.linear(129, 2)
    with pytest.raises(ValueError, match="dimensions"):
        WeightSpec("linear", (256, 2048, 512), SSFP(4))
    with pytest.raises(ValueError, match="Unsupported weight kind"):
        WeightSpec("conv2d", (2048, 512), SSFP(8))


def test_packable_geometry_does_not_assume_a_512_row_kernel():
    for depth, width in ((1280, 16384), (6400, 15872), (8192, 512)):
        assert WeightLayout.linear(depth, width).nbytes == weight_bytes(depth, width // 2)
        with pytest.raises(ValueError, match="limit|capacity"):
            LinearLayout(512, depth, width)
    with pytest.raises(ValueError, match="field DMA limit"):
        WeightLayout.linear(7424, 14848)


def test_group_rounding_and_representability():
    spec = WeightSpec.linear(64, 3)
    source = np.zeros(spec.shape, np.float32)
    source[0, :8] = [127, -128, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5]
    quantum = np.finfo(np.float16).smallest_subnormal
    source[1, 0] = quantum
    m, s = spec.quantize_linear(source)
    np.testing.assert_array_equal(m[0, :8, 0], [127, -128, 0, 2, 2, 0, -2, -2])
    np.testing.assert_array_equal(s[0, 0], [1, quantum, 1])
    assert m[0, 0, 1] == 1 and not m[..., 2].any()
    for bad in (np.float32(quantum) / 2, 1e20, np.nan, np.inf):
        source[1, 0] = bad
        with pytest.raises(ValueError, match="FP16|finite"):
            spec.quantize_linear(source)
    with pytest.raises(TypeError, match="FP16/FP32"):
        spec.quantize_linear(np.zeros(spec.shape, np.float64))
    with pytest.raises(ValueError, match="weight shape"):
        spec.quantize_linear(source.T)


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_pack_logical_weights_matches_craft(dtype):
    craft = pytest.importorskip("tiiny_craft.weights.quantize")
    layout = WeightLayout.linear(1280, 512)
    value = np.random.default_rng(13).normal(0, 0.02, layout.logical_shape).astype(dtype)[:, ::-1]
    value[0] = 0
    value[1] = np.finfo(np.float16).smallest_subnormal
    value[2] = -np.abs(value[2])
    value.setflags(write=False)
    planes = craft.quantize_ssfp_linear(value, bits=8)
    packed = pack_logical_weight(layout, value)
    np.testing.assert_array_equal(packed, pack_weights(layout, planes.mantissa, planes.scale))
    m, s = unpack_weights(layout, packed)
    np.testing.assert_array_equal(m, planes.mantissa)
    np.testing.assert_array_equal(s, planes.scale)


@pytest.mark.parametrize(("depth", "width"), [(256, 256), (256, 192)])
def test_pack_logical_w4_linear_matches_craft(depth, width):
    craft = pytest.importorskip("tiiny_craft.weights.quantize")
    spec = WeightSpec.linear(depth, width, bits=4)
    layout = WeightLayout.from_spec(spec, role="linear_w4")
    assert layout.weight_spec == spec and layout.bits == 4
    expert_spec = WeightSpec("experts", (128, 704, 2816), SSFP(4))
    assert WeightLayout.from_spec(expert_spec, role="gate").weight_spec == expert_spec
    value = np.random.default_rng(19).normal(0, 0.05, layout.logical_shape).astype(np.float16)
    planes = craft.quantize_ssfp_linear(value, bits=4)
    packed = pack_logical_weight(layout, value)
    np.testing.assert_array_equal(packed, pack_weights(layout, planes.mantissa, planes.scale))
    m, s = unpack_weights(layout, packed)
    np.testing.assert_array_equal(m, planes.mantissa)
    np.testing.assert_array_equal(s.view(np.uint16), planes.scale.view(np.uint16))
