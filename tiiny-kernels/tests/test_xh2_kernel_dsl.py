"""Offline authoring, ABI and tuning tests. No device, SDK or model files required."""

import hashlib
import inspect
import io
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def tk(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    import tiiny_kernels

    return tiiny_kernels


def test_public_language_matches_parser_and_documents_signatures(tk):
    from tiiny_kernels import language as tl
    from tiiny_kernels.compiler.frontend import _NORMS, _UNARY

    assert set(tl.__all__) == _UNARY | _NORMS.keys() | {"minimum", "maximum", "linear", "dot"}
    for name in tl.__all__:
        function = getattr(tl, name)
        signature = inspect.signature(function)
        assert inspect.getdoc(function), name
        assert signature.return_annotation is not inspect.Signature.empty, name
        assert all(p.annotation is not inspect.Parameter.empty for p in signature.parameters.values()), name


def test_decorator_preserves_host_signature_and_lists_device_options(tk):
    @tk.kernel
    def scaled(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return x + y * 0.25

    signature = inspect.signature(scaled)
    assert tuple(signature.parameters) == ("x", "y")
    assert signature.return_annotation is np.ndarray
    x = np.ones((1, 1, 128), dtype="f2")
    np.testing.assert_array_equal(scaled(x, y=x), scaled(x, x))
    for method in (scaled.compile, scaled.export):
        options = inspect.signature(method).parameters
        assert options["schedule"].default == tk.Schedule()
        assert options["out_features"].default is None
    with pytest.raises(TypeError, match="Python function"):
        tk.kernel(len)


def test_dsl_compile_forwards_debug_and_strict_odr(tk, tmp_path, monkeypatch):
    @tk.kernel
    def scaled(x):
        return x * 2.0

    def compile_recipe(self, cache, *, debug, strict_odr):
        assert debug and strict_odr
        return cache / self.name

    monkeypatch.setattr(tk.Kernel, "compile", compile_recipe)
    shape = (1, 1, 128)
    expected = tmp_path / scaled.build(shape).name
    assert scaled.compile(shape, tmp_path, debug=True, strict_odr=True) == expected
    assert scaled.plan(shape).compile(tmp_path, debug=True, strict_odr=True) == expected


def test_contracts_and_recipes_with_lut_descriptors_are_hashable(tk):
    x = tk.Port([1, 1, 128], "128C", [1, 1, 128], strides=[0, 0, 2])
    descriptor = {"shape": [1, 256]}
    v1 = tk.KernelSpec("single", [x], x, lut_header=descriptor)
    v2 = tk.KernelSpecV2(name="pair", inputs=[x], outputs=[x, x], lut_header=descriptor)
    assert v1.outputs == (x,)
    for spec in (v1, v2):
        assert len({spec, replace(spec, lut_header=dict(descriptor))}) == 1
        assert spec != replace(spec, lut_header={"shape": [2, 128]})
    recipe = tk.Kernel.from_spec(v2, "source", lut=b"table")
    assert len({recipe, replace(recipe), replace(recipe, lut=b"other")}) == 2


def test_static_lowering_and_specialization(tk):
    from tiiny_kernels import language as tl

    @tk.kernel
    def fused(x, y):
        """No dead nonlinear table or duplicate addition."""
        a = tl.silu(y)
        a = x + y
        return tl.relu(a * (x + y) - 0.25)

    shape = (1, 3, 64)
    op = fused.specialize(shape)
    recipe = op.build()
    assert recipe.spec == op.spec() == fused.build(shape).spec
    assert recipe.inputs[0].layout == "64C"
    assert recipe.source.count("vec::add(") == 1
    assert "vec::maximum" in recipe.source and "0.25f" in recipe.source
    assert recipe.lut is None
    assert recipe.key([]) == fused.build(shape).key([])
    assert recipe.key([]) != fused.build(shape, schedule=tk.Schedule(chunk=128)).key([])
    assert hash(op) == hash(fused.specialize(shape))
    x = np.arange(-2, 2, dtype="f2")
    np.testing.assert_array_equal(fused(x, x), np.maximum((x + x) ** 2 - 0.25, 0))


def test_source_binding_requires_the_declared_implementation(tk, tmp_path):
    from tiiny_kernels.xh2.bundle import inspect_bundle, verify_bundle, write_manifest
    from tiiny_kernels.xh2.compiler import archive_metadata

    def make(scale):
        @tk.kernel
        def blend(x, y):
            return x + y * scale

        return blend.specialize((1, 128, 128))

    @tk.kernel
    def add(x, y):
        return x + y

    op = make(0.5)
    recipe = op.build()
    other = make(0.25)
    assert op.spec() == other.spec()
    (tmp_path / "block.a").write_bytes(b"fixture")
    write_manifest(tmp_path, archive_metadata(recipe, "symbol"))
    assert inspect_bundle(tmp_path).recipe_sha256 == recipe.key([])
    assert op.verify(tmp_path) == recipe.verify(tmp_path) == tmp_path
    for wrong in (other, add.specialize(op.shape), replace(recipe, defines=(("SCALE", "2"),))):
        with pytest.raises(ValueError, match="implementation mismatch"):
            wrong.verify(tmp_path)
        with pytest.raises(ValueError, match="implementation mismatch"):
            wrong.bind(tmp_path, name="blend")
    verify_bundle(tmp_path, other.spec())
    write_manifest(tmp_path, recipe.metadata("legacy"))
    with pytest.raises(ValueError, match="missing kernel implementation identity"):
        op.verify(tmp_path)
    verify_bundle(tmp_path, recipe.spec)


def test_recipe_identity_includes_dependencies_and_lut(tk, tmp_path):
    from tiiny_kernels.xh2.bundle import write_manifest
    from tiiny_kernels.xh2.compiler import archive_metadata

    bundle = tmp_path / "bundle"
    bundle.mkdir()
    header = tmp_path / "detail.h"
    header.write_text("#define VALUE 1")
    (tmp_path / "top.h").write_text('#include "detail.h"')
    dependency = tmp_path / "library.a"
    dependency.write_bytes(b"v1")
    recipe = replace(
        tk.add(),
        source='#include "top.h"',
        include_dirs=(tmp_path,),
        dependency=dependency,
        lut=b"lut",
        lut_header={"type": "test"},
    )
    (bundle / "block.a").write_bytes(b"binary")
    (bundle / "lut.npy").write_bytes(recipe.lut)
    write_manifest(bundle, archive_metadata(recipe, "entry"))
    recipe.verify(bundle)
    with pytest.raises(ValueError, match="implementation mismatch"):
        replace(recipe, lut=b"new").verify(bundle)
    for path in (header, dependency):
        original = path.read_bytes()
        path.write_bytes(b"changed")
        with pytest.raises(ValueError, match="implementation mismatch"):
            recipe.verify(bundle)
        path.write_bytes(original)


def test_authoring_never_evaluates_unsupported_calls(tk):
    calls = []

    def side_effect(x):
        calls.append(x)

    def bad(x):
        return side_effect(x)

    with pytest.raises(ValueError, match=r"test_xh2_kernel_dsl.py:\d+:\d+: unsupported kernel expression"):
        tk.kernel(bad)
    assert not calls

    def conditional(x):
        if x:
            return x
        return x + x

    def defaults(x, y=1):
        return x + y

    def empty(x):
        return

    def scalar(x):
        return x, 0.5

    for fn, msg in [(conditional, "assignments"), (defaults, "positional"), (empty, "results"), (scalar, "depend on")]:
        with pytest.raises(ValueError, match=msg):
            tk.kernel(fn)


def test_invalid_language_calls(tk):
    from tiiny_kernels import language as tl

    def invalid(x):
        return tl.silu(x, axis=0)

    def bad_epsilon(x, w):
        return tl.rms_norm(x, w, eps=-1.0)

    def wrong_arity(x):
        return tl.layer_norm(x)

    for fn, reason in [(invalid, "signature"), (bad_epsilon, "eps"), (wrong_arity, "expects")]:
        with pytest.raises(ValueError, match=reason):
            tk.kernel(fn)

    @tk.kernel
    def two_tables(x):
        return tl.tanh(x) + tl.gelu(x)

    @tk.kernel
    def two_reductions(x):
        return tl.max(x) + tl.sum(x)

    for fn, reason in [(two_tables, "lookup"), (two_reductions, "single row reduction")]:
        with pytest.raises(ValueError, match=reason):
            fn.build((1, 1, 128))


@pytest.mark.parametrize("shape", [(1, 128), (2, 1, 128), (1, 0, 128), (1, 3, 96), (True, 1, 64), (1, 1 << 25, 64)])
def test_shape_validation(tk, shape):
    @tk.kernel
    def copy(x):
        return x

    with pytest.raises(ValueError):
        copy.build(shape)


@pytest.mark.parametrize(
    "settings",
    [
        {"chunk": 0},
        {"chunk": 63},
        {"chunk": 65536},
        {"pack_vps": 3},
        {"stripes": 1},
        {"stripes": True},
        {"pack_vps": 2, "chunk": 32},
        {"stripes": 8, "chunk": 64},
    ],
)
def test_bad_schedules(tk, settings):
    with pytest.raises(ValueError):
        tk.Schedule(**settings)


def test_scalar_folding_preserves_tensor_operations_and_vp_schedule(tk):
    from tiiny_kernels import language as tl

    denominator = 32

    @tk.kernel
    def literal(x, y):
        return x + y * 0.03125

    @tk.kernel
    def folded(x, y):
        scale = -(1.0 - 2.0) / (denominator * 1.0)
        return x + y * scale

    @tk.kernel
    def tensor_div(x, y):
        return x + y / 32.0

    @tk.kernel
    def norm(x, w):
        return tl.rms_norm(x, w, eps=1.0 / 1000000)

    shape = (1, 512, 4096)
    for schedule in (tk.Schedule(), tk.Schedule(stripes=4), tk.Schedule(chunk=32768)):
        assert literal.build(shape, schedule=schedule).source == folded.build(shape, schedule=schedule).source
    assert folded.build(shape).variant == "vp4"
    assert tensor_div.build(shape).variant == "rvv"
    assert "1e-06f" in norm.build((1, 1, 128)).source
    with pytest.raises(ValueError, match=r"test_xh2_kernel_dsl.py:\d+: tensor_div.*stripes=4.*div.*RVV"):
        tensor_div.build(shape, schedule=tk.Schedule(stripes=4))

    def divzero(x):
        return x * (1 / 0)

    def overflow(x):
        return x * (1024 * 64)

    for fn, reason in ((divzero, "division by zero"), (overflow, "finite scalar")):
        with pytest.raises(ValueError, match=rf"test_xh2_kernel_dsl.py:\d+:\d+: .*{reason}"):
            tk.kernel(fn)


def test_vp_plan(tk):
    @tk.kernel
    def scaled(x, y):
        return (x + 0.125) - 0.03125 * y

    schedule = tk.Schedule(stripes=4)
    recipe = scaled.build((1, 512, 4096), schedule=schedule)
    assert recipe.variant == "vp4"
    assert "Pipeline<{ .elements = 2097152, .stripes = 4, .inputs = 2, .slots = 5, .stages = 2, }>" in " ".join(
        recipe.source.split()
    )
    assert "shift<2, 0>(0.125f)" in recipe.source and "scale<3, 1>(0.03125f)" in recipe.source
    assert "sub<4, 2, 3>" in recipe.source
    with pytest.raises(ValueError, match="stripe"):
        scaled.build((1, 3, 64), schedule=schedule)
    with pytest.raises(ValueError, match="capacity"):
        scaled.build((1, 4096, 4096), schedule=schedule)
    with pytest.raises(ValueError, match="pack_vps"):
        scaled.build((1, 128, 128), schedule=tk.Schedule(pack_vps=2))


def test_tables_and_swiglu(tk):
    from tiiny_kernels import language as tl
    from tiiny_kernels.compiler.tables import table

    keys = set()
    for name in ("sigmoid", "silu", "tanh", "gelu", "exp"):
        blob, descriptor = table(name)
        buf = blob if isinstance(blob, bytes) else blob.read_bytes()
        data = np.load(io.BytesIO(buf), allow_pickle=False)
        assert data.shape == (384,) and data.dtype == np.float16 and np.isfinite(data).all()
        assert descriptor["total_size"] == data.nbytes == 768
        key = descriptor["headers"][0]["hash"]
        assert key == int.from_bytes(hashlib.sha256(data.tobytes()).digest()[:8], "little")
        keys.add(key)
    assert len(keys) == 5

    @tk.kernel
    def gated(x, y):
        return tl.silu(x) * y

    assert gated.build((1, 128, 128)).variant == "nl_vp4"
    assert gated.build((1, 3, 64)).variant == "nl_rvv"
    assert gated.build((1, 128, 128), schedule=tk.Schedule(chunk=128)).variant == "nl_rvv"

    @tk.kernel
    def double(x):
        return tl.sigmoid(x), x * tl.sigmoid(x)

    recipe = double.build((1, 3, 64))
    assert recipe.source.count("nl::apply") == 1
    assert len(recipe.spec.outputs) == 2 and recipe.lut_header["total_size"] == 768


def test_swiglu_plan_and_study_share_the_emitted_resources(tk):
    from tiiny_kernels import language as tl
    from tiiny_kernels.evaluation.runner import describe

    @tk.kernel
    def gated(x, y):
        return tl.silu(x) * y

    plan = gated.plan((1, 512, 1024))
    recipe = plan.build()
    assert plan.variant == "nl_vp4"
    assert plan.sm_layout is recipe.sm_layout and plan.sm_layout.high_water == 196608
    assert plan.execution is recipe.execution and plan.execution is not None
    resources = plan.describe()["resources"]
    assert resources["execution"] == recipe.execution.summary()
    assert describe(plan)["resources"] == describe(recipe)["resources"] == resources


def test_row_and_normalization_semantics(tk):
    from tiiny_kernels import language as tl

    @tk.kernel
    def center(x):
        return x - tl.mean(x)

    @tk.kernel
    def twice(x):
        return tl.sum(x) * 2

    @tk.kernel
    def residual(x, r, scale):
        return tl.residual_rms_norm(x, r, scale, eps=1e-5)

    @tk.kernel
    def layer(x, gamma, beta):
        return tl.layer_norm(x, gamma, beta)

    shape = (1, 9, 1024)
    assert center.build(shape).output.shape == shape
    assert twice.build(shape).output.shape == (1, 9, 1)
    assert twice.build(shape).output.describe(0, "r")["mem_size"] == 9 * 256
    spec = residual.build(shape).spec
    assert spec.weights[0][0] == "scale" and spec.weights[0][1].shape == (1024,)
    assert spec.outputs == spec.inputs
    assert tuple(k for k, _ in layer.build(shape).spec.weights) == ("gamma", "beta")
    with pytest.raises(ValueError, match="128C"):
        residual.build((1, 1, 64))
    with pytest.raises(ValueError, match="64 KiB"):
        layer.build((1, 1, 65536))
    with pytest.raises(ValueError, match="row schedule"):
        center.build(shape, schedule=tk.Schedule(chunk=128))

    x = np.random.default_rng(22).standard_normal(shape).astype("f2")
    gamma = np.ones(1024, dtype="f2")
    hidden, normalized = residual(x, -x, gamma)
    assert not hidden.any() and not normalized.any()
    np.testing.assert_allclose(center(x).mean(-1), 0, atol=1e-6)
    np.testing.assert_allclose(layer(x, gamma, gamma).mean(-1), 1, atol=1e-3)
    np.testing.assert_allclose(tl.softmax(x).sum(-1), 1, atol=1e-3)


def test_large_row_accumulators_are_scaled_before_narrowing(tk):
    from tiiny_kernels import language as tl

    @tk.kernel
    def scaled(x):
        return 0.5 * tl.sum(x)

    @tk.kernel
    def normalized(x):
        return x * tl.rsqrt(tl.dot(x, x) / 1024 + 1e-5)

    @tk.kernel
    def reused(x):
        scale = tl.sum(x) * 0.25
        return x * scale + tl.sqrt(tl.abs(scale))

    @tk.kernel
    def invalid(x):
        return x + tl.sum(5.0)

    x = np.full((1, 9, 1024), 100, dtype="f2")
    np.testing.assert_array_equal(scaled(x), 51200)
    np.testing.assert_allclose(normalized(x), 1)
    assert "0.5f * scalar" in scaled.build(x.shape).source
    source = normalized.build(x.shape).source
    assert "scalar / 1024.0f" in source
    assert source.index("inverse_root(") < source.index("vec::splat(") < source.index("vec::mul(")
    source = reused.build(x.shape).source
    assert source.count("scalar * 0.25f") == 1
    assert source.count("vec::splat(") == 2
    with pytest.raises(ValueError, match="tensor operand"):
        invalid.build(x.shape)


def test_linear_is_a_weighted_projection(tk):
    from tiiny_kernels import language as tl
    from tiiny_kernels.ops.linear.linear_weights import weight_bytes

    @tk.kernel
    def project(x, matrix):
        return tl.linear(x, matrix)

    with pytest.raises(ValueError, match="out_features"):
        project.build((1, 512, 3072))
    with pytest.raises(ValueError, match="512 rows"):
        project.build((1, 256, 3072), out_features=3072, implementation="stream_gemm_w8")
    assert project.build((1, 256, 3072), out_features=3072).variant == "base_sdk_pack"
    k = project.build((1, 512, 3072), out_features=2048, schedule=tk.Schedule(pack_vps=4))
    assert k.variant == "pack_vp4" and k.output.shape == (1, 512, 2048)
    assert len(k.inputs) == 1 and k.spec.weights[0][0] == "matrix"
    w = k.spec.weights[0][1]
    assert w.shape == (1, 1, weight_bytes(3072, 1024)) and w.dtype == "int8"
    a = np.arange(6, dtype="f2").reshape(1, 3, 2)
    np.testing.assert_array_equal(project(a, np.eye(2, dtype="f2")), a)


def test_v2_slots_metadata_and_bundle(tk, tmp_path):
    from tiiny_kernels.xh2.bundle import inspect_bundle, verify_bundle, write_manifest

    x = tk.Port((1, 2, 128), "128C", (1, 1, 128))
    buf = tk.Port((1, 1, 256), "NativeLayout", (1, 1, 1))
    spec = tk.KernelSpecV2(name="paired", inputs=(x, x), outputs=(x, x), weights=(("gamma", x),), workspaces=(buf,))
    kernel = tk.Kernel.from_spec(spec, "TK_KERNEL() {}")
    defines = dict(kernel.translation_units[0].defines)
    assert spec.scratch_slot == 4 and spec.output_slot == 5
    assert defines["TIINY_NUM_DATA_INPUTS"] == "2" and defines["TIINY_NUM_OUTPUTS"] == "2"
    assert defines["TIINY_WEIGHT_SLOT"] == "2" and defines["TIINY_WORKSPACE_SLOT"] == "3"
    metadata = kernel.metadata("entry")
    assert metadata["abi.json"] == dict(target="xh2", version=2, weights=["gamma"], workspaces=1)
    assert metadata["ports.json"] == list(range(7))
    model = metadata["model.json"]["Model"]
    assert model["inputs"][-1]["mem_size"] == 512
    assert [o["memspace"] for o in model["outputs"]] == [100005, 100006]
    assert kernel.key([]) != replace(kernel, contract=replace(spec, weights=(("beta", x),))).key([])
    (tmp_path / "block.a").write_bytes(b"synthetic")
    write_manifest(tmp_path, metadata)
    verify_bundle(tmp_path, spec)
    assert inspect_bundle(tmp_path).output_count == 2
    with pytest.raises(ValueError):
        verify_bundle(tmp_path, replace(spec, outputs=(x,)))
    (tmp_path / "block.a").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        verify_bundle(tmp_path, spec)


def test_invalid_v2_ports(tk):
    x = tk.Port((1, 2, 128), "128C", (1, 1, 128))
    spec = tk.KernelSpecV2(name="f", inputs=(x,), outputs=(x,))
    for changes in (
        dict(inputs=()),
        dict(outputs=()),
        dict(ncore=True),
        dict(workspaces=(x,)),
        dict(weights=(("dup", x), ("dup", x))),
        dict(weights=(("0", x),)),
        dict(weights=(("int8", replace(x, dtype="int8")),)),
        dict(inputs=(replace(x, shape=(1, 0, 128)),)),
        dict(inputs=(replace(x, dtype="uint64"),)),
    ):
        with pytest.raises(ValueError):
            replace(spec, **changes)
    with pytest.raises(ValueError, match="disagree"):
        replace(tk.Kernel.from_spec(spec, "source"), name="other").spec
    outputs = [x]
    frozen = replace(spec, outputs=outputs)
    outputs.clear()
    assert frozen == spec
    with pytest.raises(ValueError, match="port macros"):
        tk.Kernel.from_spec(spec, "entry", defines=(("TIINY_OUTPUT_SLOT", "0"),)).translation_units


@pytest.mark.parametrize("version", [1, 2])
def test_port_macros_cannot_be_overridden(tk, version):
    x = tk.Port((1, 2, 128), "128C", (1, 1, 128))
    if version == 1:
        recipe = tk.Kernel("pair", "entry", (x, x), x)
    else:
        contract = tk.KernelSpecV2(name="pair", inputs=(x, x), outputs=(x, x), weights=(("w", x),))
        recipe = tk.Kernel.from_spec(contract, "entry")
    expected = recipe.spec.port_defines()
    entry = tk.TranslationUnit("explicit", "source", defines=expected, is_entry=True)
    explicit = replace(recipe, source="", units=(entry,))
    assert replace(explicit, defines=expected).translation_units[0].defines == expected
    for key, _ in expected:
        bad = ((key, "-1"),)
        for invalid in (
            replace(recipe, defines=bad),
            replace(explicit, defines=bad),
            replace(explicit, units=(replace(entry, defines=bad),)),
        ):
            with pytest.raises(ValueError, match=f"port macros.*{key}="):
                invalid.translation_units


def test_xh2_rvv_silicon_guard(tk):
    from tiiny_kernels.xh2.compiler import check_rvv

    check_rvv("vle16.v v1,(a0)\nvfadd.vv v0,v1,v2")
    for instruction in ("vfsgnjx.vv", "vs1r.v", "vl8re16.v", "vfwcvt.f.f.v", "vle32.v", "vlse16.v"):
        with pytest.raises(ValueError, match="unsupported XH2"):
            check_rvv(f"40: aa bb  {instruction} v1,v2")


def test_xh2_rvv_guard_distinguishes_e32_bit_transport_from_arithmetic(tk):
    from tiiny_kernels.xh2.compiler import check_rvv

    for setup in ("vsetivli zero, 0x10, e32, m1, tu, mu", "vsetvli a6,a5,e32,m4,ta,ma"):
        prefix = f"40: 00 00 {setup}\n44: vget.x.s a0,v1,a2\n48: vadd.vv v0,v1,v2\n"
        check_rvv(prefix + "fmadd.s fa0,fa1,fa2,fa0")
        for op in ("vfmacc.vv", "vfmul.vv", "vfadd.vv", "vfdiv.vf", "vfmv.v.f"):
            with pytest.raises(ValueError, match="unsupported XH2"):
                check_rvv(prefix + f"4c <.LBB0_9>:\n4c: {op} v0,v1,v2")
        check_rvv(prefix + "vsetvli a0, a1, e16, m1, ta, ma\nvfadd.vv v0,v1,v2")
        check_rvv(prefix + "000000000000004c <another>:\n  4c: vfadd.vv v0,v1,v2")


def test_supports_checks_stripe_and_projection_capacity(tk):
    assert tk.ops.SwiGLUOp.supports(32, 128)
    assert not tk.ops.SwiGLUOp.supports(1, 128)
    with pytest.raises(ValueError, match="stripe"):
        tk.ops.SwiGLUOp(1, 128)
    assert tk.ops.LinearOp.supports(tk.ops.LinearProblem(512, 2048, 2048))
    invalid = tk.ops.LinearProblem(512, 2048, 32768)
    assert not tk.ops.LinearOp.supports(invalid)
    assert not tk.ops.LinearOp.supports("invalid")
    with pytest.raises(ValueError, match="limit|capacity"):
        tk.ops.LinearOp(invalid)


def test_tuning_study_preserves_multi_output_order(tk, tmp_path, monkeypatch):
    from tiiny_kernels import testing

    @tk.kernel
    def pair(x, y):
        return x + y, x - y

    def export(shape, destination, **kwargs):
        destination.mkdir()
        (destination / "output.hmm").write_bytes(b"fixture")
        (destination / "ports.json").write_text("{}")

    shape = (1, 8, 128)
    x = np.arange(np.prod(shape), dtype="f2").reshape(shape)
    y = np.full(shape, 0.5, "f2")
    with pytest.warns(DeprecationWarning, match="TuningStudy"):
        study = tk.TuningStudy(pair, shape, target="test", frequency_hz=1, toolchain=[])
    monkeypatch.setattr(pair, "export", export)
    root = tmp_path / "pair"
    for bad in (x, (x, y[:, :2]), (x, np.full_like(y, np.nan))):
        with pytest.raises(ValueError, match="output"):
            study.prepare(root, cache=tmp_path, inputs=(x, y), reference=bad)
    study.prepare(root, cache=tmp_path, inputs=(x, y))

    def benchmark(paths, inputs, reference, **kwargs):
        assert set(paths) == set(study.candidates)
        for actual, expected in zip(reference, pair(*inputs), strict=True):
            np.testing.assert_array_equal(actual, expected)
        return {"reverse": kwargs["reverse"]}

    device = SimpleNamespace(get_ipu_frequency=lambda index: (SimpleNamespace(value=0), 1))
    factory = SimpleNamespace(create=lambda: device)
    monkeypatch.setitem(sys.modules, "tcim_lite", SimpleNamespace(dev_ctrl=SimpleNamespace(HalDeviceFactory=factory)))
    monkeypatch.delenv("HDPL_PLATFORM", raising=False)
    monkeypatch.setattr(testing, "benchmark", benchmark)
    assert testing.measure_study(root, target="test", reverse=True)["verified"]
    (root / "reference1.npy").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum mismatch for reference1"):
        testing.measure_study(root, target="test")


def test_tuning_study_validates_order_samples_and_target(tk, tmp_path):
    @tk.kernel
    def pair(x, y):
        return x + y

    def study(target="device-test", tools=()):
        with pytest.warns(DeprecationWarning, match="TuningStudy"):
            return tk.TuningStudy(
                pair,
                (1, 512, 1024),
                target=target,
                frequency_hz=1_300_000_000,
                toolchain=list(tools),
                schedules=[tk.Schedule(chunk=32768), tk.Schedule(chunk=8192)],
            )

    tuning = study()
    assert len(tuning.candidates) == 2
    assert tuning.key != study(target="other").key and tuning.key != study(tools=["new"]).key
    assert tuning.best(tmp_path) == tk.Schedule()
    doc = dict(
        key=tuning.key,
        target=tuning.target,
        frequency_hz=tuning.frequency_hz,
        schedules={k: asdict(v) for k, v in tuning.candidates.items()},
    )
    serialized = json.dumps(doc, sort_keys=True)
    (tmp_path / "study.json").write_text(serialized)
    report = dict(
        study=hashlib.sha256(serialized.encode()).hexdigest(),
        target=tuning.target,
        frequency_hz=tuning.frequency_hz,
        verified=True,
        warmup=3,
        reverse=False,
        ms=dict(case0=[1.0] * 16, case1=[0.93] * 16),
    )
    reverse = {**report, "reverse": True}
    with pytest.raises(ValueError, match="both"):
        tuning.select(tmp_path, [report], cache=tmp_path)
    for changes in (
        {"frequency_hz": 1},
        {"target": "other"},
        {"warmup": 0},
        {"verified": False},
        {"ms": dict(case0=[1.0] * 16, case1=[float("nan")] * 16)},
        {"ms": dict(case0=[1.0] * 16, case1=[0.1] * 15)},
    ):
        with pytest.raises(ValueError):
            tuning.select(tmp_path, [report, {**reverse, **changes}], cache=tmp_path)
    slow = {**reverse, "ms": dict(case0=[1.0] * 16, case1=[0.99] * 16)}
    assert tuning.select(tmp_path, [report, slow], cache=tmp_path) == tk.Schedule()
    assert tuning.select(tmp_path, [report, reverse], cache=tmp_path) == tk.Schedule(chunk=8192)
    assert study().best(tmp_path) == tk.Schedule(chunk=8192)
    assert study("new").best(tmp_path) == tk.Schedule()

    cache = tmp_path / "tuning" / f"{tuning.key}.json"
    record = json.loads(cache.read_text())
    record["schedule"]["chunk"] = 32
    cache.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="cache"):
        tuning.best(tmp_path)


def test_tuning_rejects_invalid_fixtures_before_compile(tk, tmp_path):
    @tk.kernel
    def fn(x):
        return x + 1.0

    shape = (1, 128, 128)
    with pytest.warns(DeprecationWarning, match="TuningStudy"):
        study = tk.TuningStudy(fn, shape, target="board", frequency_hz=1, toolchain=[])
    assert any(isinstance(item, tk.VpPipelineSchedule) for item in study.candidates.values())
    for inputs in ([], [np.zeros(shape)], [np.zeros((2, 16), "f2")], [np.full(shape, np.nan, "f2")]):
        with pytest.raises(ValueError):
            study.prepare(tmp_path / "study", cache=tmp_path, inputs=inputs)
    assert not (tmp_path / "study").exists()


def test_accuracy_is_finite_and_checks_abi(tk):
    from tiiny_kernels.testing import accuracy

    x = np.zeros((3, 4), dtype="f2")
    assert accuracy(x, x)["cosine"] == 1.0
    assert accuracy(x + 1, x)["relative_l2"] is None
    assert not accuracy(-x, x)["bitwise"]
    for value in (x.reshape(4, 3), x.astype("f4"), x + np.float16(np.inf)):
        with pytest.raises(ValueError):
            accuracy(x, value)


def test_closure_constants_are_frozen_and_keyed(tk):
    from tiiny_kernels import language as tl

    def factory(eps):
        @tk.kernel
        def normalize(x, w):
            return tl.rms_norm(x, w, eps=eps)

        eps = 0.5
        return normalize

    first, second = factory(1e-6), factory(1e-3)
    shape = (1, 1, 128)
    assert first.build(shape).key([]) != second.build(shape).key([])
    data = np.full(shape, 1e-3, "f2")
    scale = np.ones(128, "f2")
    np.testing.assert_array_equal(first(data, scale), tl.rms_norm(data, scale, 1e-6))
    with pytest.raises(ValueError, match="eps"):
        factory(float("nan"))

    factor = 0.125

    @tk.kernel
    def scale_input(x):
        return x * factor

    factor = 2
    np.testing.assert_array_equal(scale_input(data), data * 0.125)
    assert "0.125f" in scale_input.build(shape).source


def test_row_dot_and_tiny_epsilon(tk):
    from tiiny_kernels import language as tl

    @tk.kernel
    def dot(x, y):
        return tl.dot(x, y)

    @tk.kernel
    def tiny(x, w):
        return tl.rms_norm(x, w, eps=1e-12)

    shape = (1, 7, 128)
    x, y = np.random.default_rng(8).standard_normal((2, *shape)).astype("f2")
    assert dot.build(shape).output.shape == (1, 7, 1)
    np.testing.assert_allclose(dot(x, y), (x.astype("f4") * y).sum(axis=-1, keepdims=True))
    assert "1e-12f" in tiny.build(shape).source
    result = tiny(np.zeros(shape, "f2"), np.ones(128, "f2"))
    assert np.isfinite(result).all() and not result.any()


def test_pack_projection_checks_manifest_and_payload(tk, tmp_path):
    from tiiny_kernels.ops.linear import pack_from_package, pack_weights

    width, depth = 512, 1280
    size = width * depth // 2
    parts = []
    bindings = []
    entries = []
    data = bytearray()
    for i, n in enumerate([size, size // 64, size // 32] * 2):
        plane = np.full(n, i + 1, dtype=np.uint8)
        parts.append(plane)
        key = hex(int.from_bytes(hashlib.sha256(plane).digest()[:8], "little"))
        entries.append(dict(hash=key, size=n, offset=len(data)))
        data.extend(plane.tobytes())
        source = dict(
            parameter="v.weight",
            parameter_shape=[width, depth],
            representation="ssfp_linear",
            bits=8,
            part="mantissa" if n == size else "scale",
            shape=[depth // 64, 64 if n == size else 1, width],
            dtype="int8" if n == size else "float16",
        )
        bindings.append(dict(weight_hash=key, table_slot=i, sources=[source]))
    graph = dict(
        file="x.hmm", parameter_bindings=bindings, sub_models=[dict(weight_hashes=[e["hash"] for e in entries])]
    )
    index = dict(format_version=1, binary_file="weights.bin", binary_size=len(data), graphs=[graph], weights=entries)
    path = tmp_path / "weights.bin.json"
    binary = tmp_path / "weights.bin"
    binary.write_bytes(data)

    def load():
        path.write_text(json.dumps(index))
        return pack_from_package(tmp_path, "v.weight")

    expected = pack_weights([parts[:3], parts[3:]], depth, width // 2)
    np.testing.assert_array_equal(load(), expected)
    bindings[0]["table_slot"] = 1
    with pytest.raises(ValueError, match="slots"):
        load()
    bindings[0]["table_slot"] = 0
    entries[0]["offset"] = 1
    with pytest.raises(ValueError, match="plane"):
        load()
    entries[0]["offset"] = 0
    bindings[1]["sources"][0]["bits"] = 4
    with pytest.raises(ValueError, match="plane"):
        load()
    bindings[1]["sources"][0]["bits"] = 8
    data[9] ^= 1
    binary.write_bytes(data)
    with pytest.raises(ValueError, match="checksum"):
        load()


def test_automatic_large_map_schedule_and_overrides(tk):
    @tk.kernel
    def fused(x, y):
        return (x + y) * y

    @tk.kernel
    def residual(x, y):
        return 0.03125 * x + y

    @tk.kernel
    def other(x, y):
        return x * y + y

    for width, stripes in ((2048, 8), (3072, 12), (4096, 16), (8192, 32)):
        shape = (1, 512, width)
        for fn in (fused, residual):
            default = fn.build(shape)
            assert default.variant == "vp4"
            assert default == fn.build(shape, schedule=tk.Schedule(stripes=stripes))
            assert fn.build(shape, schedule=tk.Schedule(chunk=32768)).variant == "rvv"
            assert default.spec == fn.build(shape, schedule=tk.Schedule(stripes=4)).spec
        assert other.build(shape).variant == "rvv"
    for width in (128, 1024, 2048 + 64, 2304, 8704):
        assert fused.build((1, 512, width)).variant == "rvv"


def test_portable_case_roundtrip_and_stale_payload(tk, tmp_path, monkeypatch):
    from tiiny_kernels import testing

    @tk.kernel
    def pair(x, y):
        return x + y, x * y

    shape = (1, 3, 64)
    data = np.random.default_rng(8).standard_normal((2, *shape)).astype("f2")
    expected = pair(*data)
    recipe = pair.build(shape)

    def export(self, directory, *, cache, weights):
        assert self == recipe and weights is None
        directory.mkdir()
        ports = dict(inputs=["x", "y", "scratch"], outputs=["sum", "prod"])
        (directory / "ports.json").write_text(json.dumps(ports))
        (directory / "output.hmm").write_bytes(b"test")

    def check(paths, inputs, reference, **kwargs):
        assert paths == {"case": tmp_path / "case"}
        np.testing.assert_array_equal(inputs, data)
        np.testing.assert_array_equal(reference, expected)
        return {"checked": True}

    monkeypatch.setattr(tk.Kernel, "export", export)
    monkeypatch.setattr(testing, "benchmark", check)
    root = recipe.export_case(data, expected, tmp_path / "case", cache=tmp_path)
    assert testing.check_case(root) == dict(op="pair", shape=shape, checked=True)
    with pytest.raises(FileExistsError):
        recipe.export_case(data, expected, root, cache=tmp_path)
    (root / "ports.json").write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        testing.check_case(root)


def test_validate_fixtures_before_device_build(tk, tmp_path):
    from tiiny_kernels import language as tl

    @tk.kernel
    def norm(x, gamma):
        return tl.rms_norm(x, gamma)

    shape = (1, 3, 128)
    x = np.ones(shape, "f2")
    recipe = norm.build(shape)
    for weights in (None, {"gamma": np.ones(128)}, {"gamma": x}, {"wrong": x}):
        with pytest.raises(ValueError, match="weights|gamma"):
            recipe.export(tmp_path / "hmm", cache=tmp_path, weights=weights)
    for inputs, ref in (([], x), ([x[:, :, :1]], x), ([x.astype("f4")], x), ([x], (x, x)), ([x], x * np.nan)):
        with pytest.raises(ValueError, match="input|output"):
            recipe.export_case(inputs, ref, tmp_path / "case", cache=tmp_path)
    assert not list(tmp_path.iterdir())


_MODULE_GLOBAL_SCALE = 0.25


def test_module_global_constants_are_frozen(tk):
    global _MODULE_GLOBAL_SCALE
    original = _MODULE_GLOBAL_SCALE
    try:

        @tk.kernel
        def scale_global(x):
            return x * _MODULE_GLOBAL_SCALE

        _MODULE_GLOBAL_SCALE = 4.0
        shape = (1, 1, 128)
        data = np.full(shape, 2.0, "f2")
        np.testing.assert_array_equal(scale_global(data), np.full(shape, 0.5, "f2"))
        assert "0.25f" in scale_global.build(shape).source
    finally:
        _MODULE_GLOBAL_SCALE = original


def test_vp4_unary_neg_and_scalar_minus_tensor(tk):
    @tk.kernel
    def neg(x):
        return -x

    @tk.kernel
    def one_minus(x):
        return 1.0 - x

    shape = (1, 512, 4096)
    schedule = tk.Schedule(stripes=4)
    neg_recipe = neg.build(shape, schedule=schedule)
    assert neg_recipe.variant == "vp4"
    config = "Pipeline<{ .elements = 2097152, .stripes = 4, .inputs = 1, .slots = 2, .stages = 2, }>"
    assert config in " ".join(neg_recipe.source.split())
    assert "scale<1, 0>(-1.0f)" in neg_recipe.source
    assert "shift<" not in neg_recipe.source

    sub_recipe = one_minus.build(shape, schedule=schedule)
    assert sub_recipe.variant == "vp4"
    assert config in " ".join(sub_recipe.source.split())
    assert "scale<1, 0>(-1.0f)" in sub_recipe.source
    assert "shift<1, 1>(1.0f)" in sub_recipe.source

    x = np.array([[[0.5, -2.0]]], dtype="f2")
    np.testing.assert_array_equal(neg(x), -x)
    np.testing.assert_array_equal(one_minus(x), np.float16(1.0) - x)


def test_extended_vec_ops_use_kernel_header(tk):
    from tiiny_kernels import language as tl

    @tk.kernel
    def inv(x):
        return tl.rsqrt(tl.abs(x) + 1.0)

    source = inv.build((1, 3, 64)).source
    assert "#include <tiiny/kernel.h>" in source
    assert "tile.h" not in source


def test_should_check_rvv_covers_public_headers_and_overrides(tk, tmp_path):
    from tiiny_kernels.xh2.compiler import _should_check_rvv

    port = tk.Port((1, 1, 128), "128C", (1, 1, 128))
    for header in ("kernel.h", "tile.h", "row.h"):
        src = tmp_path / f"manual_{header}.cpp"
        src.write_text(f"#include <tiiny/{header}>\nTK_KERNEL() {{}}\n")
        manual = tk.Kernel.from_file("manual", src, (port,), port)
        assert manual.op_kind is None
        assert _should_check_rvv(manual)
        assert not _should_check_rvv(replace(manual, check_rvv=False))
        generated = replace(manual, source='#include "gen.h"\n', generated_headers=(("gen.h", manual.source),))
        assert _should_check_rvv(generated)
        assert not _should_check_rvv(replace(generated, check_rvv=False))

    legacy = tk.Kernel("attn", "/* custom */\nvoid f() {}", (port,), port, op_kind="attention")
    assert not _should_check_rvv(legacy)
    assert _should_check_rvv(replace(legacy, check_rvv=True))


def test_tuning_study_npz_and_legacy_npy_fallback(tk, tmp_path, monkeypatch):
    from tiiny_kernels import testing

    @tk.kernel
    def pair(x, y):
        return x + y, x - y

    def export(shape, destination, **kwargs):
        destination.mkdir()
        (destination / "output.hmm").write_bytes(b"fixture")
        (destination / "ports.json").write_text("{}")

    shape = (1, 8, 128)
    x = np.arange(np.prod(shape), dtype="f2").reshape(shape)
    y = np.full(shape, 0.5, "f2")
    with pytest.warns(DeprecationWarning, match="TuningStudy"):
        study = tk.TuningStudy(pair, shape, target="test", frequency_hz=1, toolchain=[])
    monkeypatch.setattr(pair, "export", export)
    root = tmp_path / "pair"
    study.prepare(root, cache=tmp_path, inputs=(x, y))
    doc = json.loads((root / "study.json").read_text())
    assert "inputs.npz" in doc["files"] and "inputs.npy" not in doc["files"]
    assert doc["input_count"] == 2

    def benchmark(paths, inputs, reference, **kwargs):
        assert len(inputs) == 2
        for actual, expected in zip(inputs, (x, y), strict=True):
            np.testing.assert_array_equal(actual, expected)
        for actual, expected in zip(reference, pair(x, y), strict=True):
            np.testing.assert_array_equal(actual, expected)
        return {"reverse": kwargs["reverse"]}

    device = SimpleNamespace(get_ipu_frequency=lambda index: (SimpleNamespace(value=0), 1))
    factory = SimpleNamespace(create=lambda: device)
    monkeypatch.setitem(sys.modules, "tcim_lite", SimpleNamespace(dev_ctrl=SimpleNamespace(HalDeviceFactory=factory)))
    monkeypatch.delenv("HDPL_PLATFORM", raising=False)
    monkeypatch.setattr(testing, "benchmark", benchmark)
    assert testing.measure_study(root, target="test")["verified"]

    # Legacy inputs.npy fallback
    legacy_root = tmp_path / "legacy"
    legacy_root.mkdir()
    for name in (*study.candidates, "reference.npy", "reference1.npy"):
        src = root / name
        dst = legacy_root / name
        if src.is_dir():
            dst.mkdir()
            for child in src.iterdir():
                (dst / child.name).write_bytes(child.read_bytes())
        else:
            dst.write_bytes(src.read_bytes())
    np.save(legacy_root / "inputs.npy", np.stack((x, y)))
    legacy_files = {k: v for k, v in doc["files"].items() if k != "inputs.npz"}
    legacy_files["inputs.npy"] = hashlib.sha256((legacy_root / "inputs.npy").read_bytes()).hexdigest()
    legacy_doc = {k: v for k, v in doc.items() if k != "input_count"}
    legacy_doc["files"] = legacy_files
    (legacy_root / "study.json").write_text(json.dumps(legacy_doc, sort_keys=True))
    assert testing.measure_study(legacy_root, target="test")["verified"]

    # Tampered inputs.npz must fail checksum validation
    (root / "inputs.npz").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="checksum mismatch for inputs.npz"):
        testing.measure_study(root, target="test")


def test_unified_kernel_constructors_and_export_helpers(tk, tmp_path, monkeypatch):
    x = tk.Port((1, 2, 128), "128C", (1, 1, 128))
    v1 = tk.KernelSpec("v1_op", (x,), x)
    v2 = tk.KernelSpecV2(name="v2_op", inputs=(x,), outputs=(x, x))
    src = tmp_path / "entry.cpp"
    src.write_text("TK_KERNEL() {}")

    k1 = tk.Kernel.from_spec(v1, "TK_KERNEL() {}")
    assert k1.spec == v1 and k1.contract is None
    k1_file = tk.Kernel.from_file(v1, src)
    assert k1_file.spec == v1 and src.parent.resolve() in k1_file.include_dirs
    k2_file = tk.Kernel.from_file(v2, src)
    assert k2_file.spec == v2 and k2_file.contract == v2 and src.parent.resolve() in k2_file.include_dirs
    assert k1_file.with_spec(v2).spec == v2
    assert k2_file.with_spec(v1).spec == v1 and k2_file.with_spec(v1).contract is None
    with pytest.raises(TypeError, match="KernelSpec"):
        tk.Kernel.from_spec(object(), "")
    with pytest.raises(ValueError, match="Do not pass inputs"):
        tk.Kernel.from_file(v1, src, (x,), x)
    with pytest.raises(ValueError, match="requires inputs and output"):
        tk.Kernel.from_file("raw", src)

    @tk.kernel
    def add_one(a):
        return a + 1.0

    calls = []

    def fake_export(self, output_dir, *, cache, weights=None, input_names=None):
        calls.append(("export", self.name, input_names, weights))
        return "artifact"

    def fake_export_case(self, inputs, reference, output_dir, *, cache, weights=None):
        calls.append(("case", self.name, reference, weights))
        return Path(output_dir)

    monkeypatch.setattr(tk.Kernel, "export", fake_export)
    monkeypatch.setattr(tk.Kernel, "export_case", fake_export_case)

    op = add_one.specialize((1, 2, 128))
    assert op.export(tmp_path / "out", cache=tmp_path) == "artifact"
    assert calls[-1] == ("export", "add_one", ("a",), None)

    data = np.ones((1, 2, 128), dtype="f2")
    assert add_one.export_case((1, 2, 128), (data,), tmp_path / "c1", cache=tmp_path) == tmp_path / "c1"
    np.testing.assert_array_equal(calls[-1][2], data + np.float16(1.0))

    assert op.export_case((data,), data + 1, tmp_path / "c2", cache=tmp_path) == tmp_path / "c2"
    assert calls[-1][0] == "case" and calls[-1][1] == "add_one"

    with pytest.raises(ValueError, match="explicit reference"):
        add_one.export_case((1, 2, 128), (data,), tmp_path / "c3", cache=tmp_path, weights={"w": data})


def test_residual_rmsnorm_op_alias_and_sdk_isolation(tk):
    assert tk.ops.ResidualRMSNormOp is tk.ops.ResidualRMSNorm
    assert "residual_rmsnorm" in tk.ops.list_ops()
    root = Path(tk.__file__).resolve().parent
    sdk_file = root / "xh2" / "sdk.py"
    offenders = [
        str(path.relative_to(root))
        for path in root.rglob("*.py")
        if path != sdk_file and "tiiny_ir.xh2." in path.read_text(encoding="utf-8")
    ]
    assert offenders == []


def test_typed_schedules_and_shape_map_linear(tk):
    from tiiny_kernels import language as tl
    from tiiny_kernels.ops.linear import LinearSchedule

    assert tk.RvvSchedule(chunk=128).elements(4096) == 128
    assert tk.Schedule(chunk=128).resolve() == tk.RvvSchedule(chunk=128)
    assert tk.Schedule(stripes=8).resolve() == tk.VpPipelineSchedule(stripes=8)
    assert tk.Schedule(pack_vps=2).resolve() == tk.ProjectionSchedule(pack_vps=2)
    assert tk.Schedule().resolve() is None
    for bad in (
        lambda: tk.RvvSchedule(chunk=15),
        lambda: tk.VpPipelineSchedule(stripes=3),
        lambda: tk.RowSchedule(batch=3),
        lambda: tk.RowSchedule(batch=8, force_rvv=True),
        lambda: tk.RowSchedule(force_rvv=1),
        lambda: tk.ProjectionSchedule(pack_vps=3),
    ):
        with pytest.raises(ValueError):
            bad()

    @tk.kernel
    def scaled(x, y):
        return x + y * 0.5

    shape = (1, 512, 4096)
    assert scaled.build(shape, schedule=tk.VpPipelineSchedule(stripes=8)) == scaled.build(
        shape, schedule=tk.Schedule(stripes=8)
    )
    assert scaled.build(shape, schedule=tk.RvvSchedule(chunk=1024)) == scaled.build(
        shape, schedule=tk.Schedule(chunk=1024)
    )
    with pytest.raises(ValueError, match="elementwise kernels require"):
        scaled.build(shape, schedule=tk.RowSchedule(force_rvv=True))

    @tk.kernel
    def project(x, matrix):
        return tl.linear(x, matrix)

    k_map = project.build({"x": (1, 512, 3072), "matrix": (2048, 3072)}, schedule=tk.ProjectionSchedule(pack_vps=4))
    k_legacy = project.build((1, 512, 3072), out_features=2048, schedule=tk.Schedule(pack_vps=4))
    k_lin = project.build({"x": (1, 512, 3072), "matrix": (2048, 3072)}, schedule=LinearSchedule(pack_vps=4))
    assert k_map == k_legacy == k_lin
    with pytest.raises(ValueError, match="disagrees"):
        project.build({"x": (1, 512, 3072), "matrix": (2048, 3072)}, out_features=1024)
    with pytest.raises(ValueError, match="ProjectionSchedule"):
        project.build({"x": (1, 512, 3072), "matrix": (2048, 3072)}, schedule=tk.RowSchedule())
    with pytest.raises(ValueError, match="weight must have shape"):
        project.build({"x": (1, 512, 3072), "matrix": (2048, 1024)})


def test_row_slots_follow_data_then_weights_independent_of_mapping_order(tk):
    from tiiny_kernels import language as tl
    from tiiny_kernels.compiler.row_layout import plan_row_layout

    @tk.kernel
    def modulate(x, gamma, gate, beta, shift, residual):
        h = x + residual
        return h, tl.layer_norm(h, gamma, beta) * gate + shift

    full = (1, 7, 128)
    shapes = {
        "beta": (128,),
        "residual": full,
        "gate": (1, 7, 1),
        "x": full,
        "shift": (128,),
        "gamma": (128,),
    }
    op = modulate.specialize(shapes)
    assert op == modulate.specialize(dict(reversed(shapes.items())))
    layout = plan_row_layout(modulate.program, full, shapes)
    assert layout.slots == {0: 0, 2: 1, 4: 2, 5: 3, 1: 4, 3: 5}
    assert layout.scalar_inputs == {2}
    assert layout.broadcast_mask == 0b110100
    assert layout.row_scalar_mask == 0b000010
    spec = op.build().spec
    assert tuple(p.shape for p in spec.inputs) == (full, (1, 7, 1), (128,), full)
    assert tuple(name for name, _ in spec.weights) == ("gamma", "beta")
    assert tuple(p.shape for p in spec.outputs) == (full, full)


def test_broadcast_and_composable_norm_softmax_lowering(tk):
    from tiiny_kernels import language as tl
    from tiiny_kernels.compiler import _data_input_names

    @tk.kernel
    def modulate(x, scale, shift):
        return x * (1.0 + scale) + shift

    mod_k = modulate.build({"x": (1, 256, 1024), "scale": (1, 1, 1024), "shift": (1, 1, 1024)})
    assert mod_k.variant == "broadcast_rvv"
    assert "for_each_layout<256, 1024, 3, 6u, 0u, false>" in mod_k.source
    assert [p.shape for p in mod_k.inputs] == [(1, 256, 1024), (1, 1, 1024), (1, 1, 1024)]

    @tk.kernel
    def bias_silu(x, bias):
        return tl.silu(x + bias)

    bs_k = bias_silu.build({"x": (1, 64, 1024), "bias": (1024,)})
    assert bs_k.variant == "nl_broadcast_rvv" and bs_k.lut is not None
    assert "for_each_layout<64, 1024, 2, 2u, 0u, true>" in bs_k.source

    @tk.kernel
    def row_scale(x, s):
        return x * s

    rs_k = row_scale.build({"x": (1, 16, 128), "s": (1, 16, 1)})
    assert "for_each_layout<16, 128, 2, 0u, 2u, false>" in rs_k.source
    assert "vec::lane(" in rs_k.source

    @tk.kernel
    def adaln(x, w, scale, shift):
        return tl.rms_norm(x, w) * (1.0 + scale) + shift

    adaln_op = adaln.specialize({"x": (1, 256, 1024), "w": (1024,), "scale": (1, 1, 1024), "shift": (1, 1, 1024)})
    adaln_k = adaln_op.build()
    assert adaln_k.variant == "rms_norm"
    assert [p.shape for p in adaln_k.spec.inputs] == [(1, 256, 1024), (1, 1, 1024), (1, 1, 1024)]
    assert tuple(n for n, _ in adaln_k.spec.weights) == ("w",)
    assert _data_input_names(adaln.program, adaln_k) == ("x", "scale", "shift")
    # w gets slot 3 (after 3 data inputs); broadcast_mask covers scale(1), shift(2), w(3) = 0b1110 = 14
    assert "for_each_layout<256, 1024, 4, 14u, 0u, false>" in adaln_k.source
    assert "vec::read(3 * tiiny::bank_bytes + offset)" in adaln_k.source
    assert "normalize_bank<1024, false," in adaln_k.source

    @tk.kernel
    def natural_res_norm(x, y, w):
        h = x + y
        return h, tl.rms_norm(h, w)

    nrn_k = natural_res_norm.build({"x": (1, 16, 128), "y": (1, 16, 128), "w": (128,)})
    assert len(nrn_k.spec.outputs) == 2
    assert tuple(n for n, _ in nrn_k.spec.weights) == ("w",)
    assert "normalize_bank<128, false," in nrn_k.source

    @tk.kernel
    def gated_ln(x, y, w, b, gate):
        return tl.layer_norm(x + y, w, b) * gate

    ln_k = gated_ln.build({"x": (1, 16, 128), "y": (1, 16, 128), "w": (128,), "b": (128,), "gate": (1, 1, 128)})
    assert ln_k.variant == "layer_norm"
    assert tuple(n for n, _ in ln_k.spec.weights) == ("w", "b")
    assert "normalize_bank<128, true," in ln_k.source

    @tk.kernel
    def scaled_softmax(x, mask):
        return tl.softmax(x * 0.125 + mask)

    sm_k = scaled_softmax.build({"x": (1, 64, 1024), "mask": (1, 1, 1024)})
    assert sm_k.variant == "softmax" and sm_k.lut is not None
    assert "softmax_bank<1024," in sm_k.source

    @tk.kernel
    def weighted_sum(x, w):
        return tl.sum(x * w)

    ws_k = weighted_sum.build({"x": (1, 8, 128), "w": (1, 1, 128)})
    assert ws_k.variant == "sum" and ws_k.output.shape == (1, 8, 1)


def test_row_broadcast_preserves_each_result_shape(tk):
    from tiiny_kernels import language as tl

    @tk.kernel
    def side_outputs(x, s, c):
        return x + s, s, c, tl.softmax(s)

    @tk.kernel
    def row_sum(x, s):
        return tl.sum(x) + s

    @tk.kernel
    def invalid(x, s):
        return x + tl.rms_norm(s, x)

    shapes = {"x": (1, 9, 64), "s": (1, 9, 1), "c": (64,)}
    k = side_outputs.build(shapes)
    assert [port.shape for port in k.spec.outputs] == [*shapes.values(), shapes["s"]]
    assert k.spec.outputs[1].describe(0, "s")["mem_size"] == 9 * 256
    assert k.lut is None
    assert row_sum.build({name: shapes[name] for name in ("x", "s")}).output.shape == shapes["s"]
    with pytest.raises(ValueError, match=r"rms_norm.*line .*width"):
        invalid.build({"x": shapes["x"], "s": shapes["s"]})


def test_row_schedule_and_tuning_study(tk):
    from tiiny_kernels import language as tl

    @tk.kernel
    def norm(x, w):
        return tl.rms_norm(x, w)

    shape = (1, 256, 1024)
    k_b8 = norm.build(shape, schedule=tk.RowSchedule(batch=8))
    assert "normalize<256, 1024, false, false, 8>" in k_b8.source
    k_rvv = norm.build(shape, schedule=tk.RowSchedule(force_rvv=True))
    assert "normalize<256, 1024, false, false, 1>" in k_rvv.source
    with pytest.raises(ValueError, match="invalid for shape"):
        norm.build((1, 9, 1024), schedule=tk.RowSchedule(batch=8))

    with pytest.warns(DeprecationWarning, match="TuningStudy"):
        study = tk.TuningStudy(norm, shape, target="board", frequency_hz=1_300_000_000, toolchain=[])
    assert tk.RowSchedule(force_rvv=True) in study.candidates.values()
    assert tk.RowSchedule(batch=8) in study.candidates.values()
    assert tk.RowSchedule(batch=32) in study.candidates.values()
    assert len(study.candidates) >= 3
