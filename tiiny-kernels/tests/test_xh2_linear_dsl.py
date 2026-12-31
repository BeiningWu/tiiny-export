"""A projection lives in logical [N,K] space until a checked entry is selected."""

from dataclasses import asdict, replace

import numpy as np
import pytest

import tiiny_kernels as tk
import tiiny_kernels.language as tl
from tiiny_kernels.evaluation.fixtures import Fixtures, array_hash
from tiiny_kernels.evaluation.selection import _numerics
from tiiny_kernels.kernel_op import ContractError
from tiiny_kernels.testing import compare_output
from tiiny_kernels.xh2 import weights as backend


@tk.kernel
def project(hidden, matrix):
    return tl.linear(hidden, matrix)


@tk.kernel
def fused(hidden, matrix):
    projection = tl.linear(hidden, matrix)
    return tl.silu(projection)


SHAPE = (1, 512, 2048)
WEIGHT = tk.WeightSpec.linear(2048, 512)
ACCURACY = tk.CosineL2(min_cosine=0.999, max_relative_l2=0.02)


def test_dsl_and_structured_linear_share_the_same_weighted_entry():
    declared = {"matrix": WEIGHT}
    plain = project.plan(SHAPE, weights=declared)
    generated = project.plan(SHAPE, weights=declared, implementation="base")
    activated = fused.plan({"hidden": SHAPE, "matrix": WEIGHT.shape})
    structured = tk.ops.resolve_linear(
        tk.ops.LinearProblem(512, 2048, 512), activation="silu", name="fused", weight_name="matrix"
    )
    assert plain.describe()["implementation"] == "stream_gemm_w8"
    assert plain.implementation == plain.describe()["implementation"]
    assert fused.plan({"hidden": SHAPE}, weights=declared).describe() == activated.describe()
    assert generated.describe()["implementation"] == activated.describe()["implementation"] == "base"
    assert generated.spec() == plain.spec()
    assert generated.spec().weight_layouts == activated.spec().weight_layouts
    assert generated.describe()["plan_id"] != plain.describe()["plan_id"]
    assert activated.spec() == structured.spec()
    assert activated.execution == structured.execution
    assert activated.build().source == structured.build().source
    assert activated.describe()["weights"] == {"matrix": WEIGHT.to_dict()}
    assert activated.input_names == ("hidden",)
    assert activated.spec().output.shape == (1, 512, 512)
    assert generated.edit(pack_vps=4).describe()["implementation"] == "base"
    assert activated.edit(pack_vps=2).spec() == activated.spec()
    assert activated.describe()["resources"]["sm_regions"]["output"]["phases"] == ["project", "silu", "store"]


def test_epilogue_source_map_uses_live_expression_ids():
    @tk.kernel
    def with_unused(hidden, matrix):
        _unused = hidden + hidden
        return tl.silu(tl.linear(hidden, matrix))

    plan = with_unused.plan(SHAPE, weights={"matrix": WEIGHT})
    nodes = {row["op"]: row["id"] for row in plan.describe()["expressions"]}
    assert "add" not in nodes
    assert plan.describe()["command_sources"] == {"TE": nodes["linear"], "NL_FP": nodes["silu"]}
    entry = plan.build()
    assert [node for _, node in entry.source_map] == [nodes["linear"], nodes["silu"]]
    assert "Projection::project" in entry.source.splitlines()[entry.source_map[0][0] - 1]
    assert "applyInPlace" in entry.source.splitlines()[entry.source_map[1][0] - 1]


def test_no_implicit_fallback_for_quantization_or_unsupported_fusions():
    @tk.kernel
    def unsupported(hidden, matrix):
        return tl.exp(tl.linear(hidden, matrix))

    with pytest.raises(ValueError, match="Unsupported SSFP4"):
        project.plan(SHAPE, weights={"matrix": tk.WeightSpec.linear(2048, 512, bits=4)})
    with pytest.raises(ValueError, match="named 'matrix'"):
        project.plan(SHAPE, weights={"weight": WEIGHT})
    with pytest.raises(ValueError, match="shape disagrees"):
        project.plan(SHAPE, out_features=1024, weights={"matrix": WEIGHT})
    with pytest.raises(ValueError, match="shape disagrees"):
        project.plan({"hidden": SHAPE, "matrix": (1024, 2048)}, weights={"matrix": WEIGHT})
    with pytest.raises(ValueError, match="shape disagrees"):
        project.plan(SHAPE, weights={"matrix": tk.WeightSpec.linear(4096, 512)})
    with pytest.raises(TypeError, match="WeightSpec"):
        project.plan(SHAPE, weights={"matrix": WEIGHT.shape})
    with pytest.raises(ValueError, match="cannot fuse"):
        fused.plan(SHAPE, weights={"matrix": WEIGHT}, implementation="stream_gemm_w8")
    with pytest.raises(ValueError, match="optional preset activation and optional residual add"):
        unsupported.plan(SHAPE, weights={"matrix": tk.WeightSpec.linear(2048, 2048)})
    with pytest.raises(ValueError, match="Unknown Linear implementation"):
        project.plan(SHAPE, weights={"matrix": WEIGHT}, implementation="missing")


@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_task_keeps_reference_matrix_and_caches_packed_tables(tmp_path, monkeypatch, dtype):
    plan = fused.plan(SHAPE, weights={"matrix": WEIGHT})
    rng = np.random.default_rng(87)
    matrix = rng.normal(0, 0.02, WEIGHT.shape).astype(dtype)
    hidden = rng.normal(size=SHAPE).astype("f2")
    samples = {"first": dict(hidden=hidden, matrix=matrix), "second": dict(hidden=-hidden, matrix=matrix)}
    task = tk.Task.from_plan(plan, samples=samples, accuracy=ACCURACY)
    assert task.weights["matrix"].dtype == dtype
    assert task.weight_specs["matrix"] == WEIGHT
    assert task.plan(fused).spec() == plan.spec()
    assert task.plan(plan.build()).spec == plan.spec()
    assert task.describe()["weight_specs"] == {"matrix": WEIGHT.to_dict()}
    expected = fused(hidden, matrix)
    packed = plan.pack_weights({"matrix": matrix})["matrix"]
    matrix.fill(0)
    host = task.fixtures
    np.testing.assert_array_equal(host.cases[0].expected[0], expected)
    assert host.cases[0].weights["matrix"].dtype == dtype
    assert not host.cases[0].weights["matrix"].flags.writeable
    assert host.for_device(()) is host
    device = host.for_device(plan.weight_layouts)
    monkeypatch.setattr(backend, "pack_logical_weight", lambda *_: pytest.fail("repacked an identical table"))
    again = host.for_device(plan.edit(pack_vps=2).weight_layouts)
    table = device.cases[0].weights["matrix"]
    assert table is device.cases[1].weights["matrix"] is again.cases[0].weights["matrix"]
    assert not table.flags.writeable and table.dtype == np.int8
    np.testing.assert_array_equal(table, packed)
    assert device.cases[0].expected is host.cases[0].expected
    assert device.contract["logical_task_id"] == host.task_id
    assert device.contract["weights"][0]["layout_fingerprint"] == dict(plan.spec().weight_layouts)["matrix"]
    device.save(tmp_path)
    archived = Fixtures.load(tmp_path, device.task_id, device.describe())
    np.testing.assert_array_equal(archived.cases[0].weights["matrix"], packed)


def test_explicit_logical_task_checks_the_physical_abi():
    plan = project.plan(SHAPE, weights={"matrix": WEIGHT})
    spec = plan.spec()
    task = tk.Task(
        name="project",
        inputs={"hidden": spec.inputs[0]},
        weights={"matrix": WEIGHT},
        outputs={"out": spec.output},
        reference=project,
    )
    assert task.validate(spec) == plan.weight_layouts
    assert task.plan(project).spec() == spec
    with pytest.raises(ContractError, match="selected implementation"):
        task.spec()
    with pytest.raises(ContractError, match="layout disagree"):
        task.validate(replace(spec, weight_layouts=(("matrix", "0" * 64),)))
    wrong = replace(spec.weights[0][1], shape=(1, 1, 256))
    with pytest.raises(ContractError, match="layout disagree"):
        task.validate(replace(spec, weights=(("matrix", wrong),)))
    with pytest.raises(ContractError, match="mismatched weights"):
        task.validate(replace(spec, weight_layouts=()))
    with pytest.raises(ContractError, match="named weight slots"):
        plan.pack_weights({"wrong": np.zeros(WEIGHT.shape, dtype="f2")})
    with pytest.raises(ValueError, match="logical weight shape"):
        plan.pack_weights({"matrix": np.zeros(WEIGHT.shape[::-1], dtype="f2")})
    with pytest.raises(ValueError, match="provide explicit samples"):
        _ = task.fixtures


@pytest.mark.parametrize(
    ("actual", "expected", "ok"),
    [
        ([0.0, 0.0], [0.0, 0.0], True),
        ([0.0, 0.01], [0.0, 0.0], False),
        ([1.01, 0.0], [1.0, 0.0], True),
        ([1.1, 0.0], [1.0, 0.0], False),
        ([np.inf, 0.0], [1.0, 0.0], False),
    ],
)
def test_cosine_l2_device_evidence(actual, expected, ok):
    x = np.asarray(actual, dtype="f2")
    ref = np.asarray(expected, dtype="f2")
    contract = {"accuracy": dict(kind="CosineL2", **asdict(ACCURACY)), "outputs": [{"name": "out"}]}
    metrics = dict(sha256=array_hash(x), **compare_output(x, ref, contract["accuracy"]))
    assert metrics["passed"] is ok
    failures = []
    _numerics([metrics], {"output0": array_hash(ref)}, contract, "native", "test", failures)
    assert len(failures) == int(not ok)


def test_cosine_l2_requires_both_bounds_and_rejects_forged_pass():
    x = np.array([1, 0.01], dtype="f4")
    ref = np.array([1, 0], dtype="f4")
    rule = dict(kind="CosineL2", min_cosine=1.0, max_relative_l2=0.02)
    assert compare_output(x, x, rule)["passed"]
    metrics = compare_output(x, ref, rule)
    assert not metrics["passed"] and metrics["relative_l2"] < rule["max_relative_l2"]
    contract = {"accuracy": rule, "outputs": [{"name": "out"}]}
    with pytest.raises(ValueError, match="inconsistent CosineL2 verdict"):
        _numerics([dict(metrics, passed=True, sha256=array_hash(x))], {"output0": array_hash(ref)}, contract, "x", "y")
    with pytest.raises(ValueError, match="min_cosine"):
        tk.CosineL2(min_cosine=np.nan, max_relative_l2=0.01)
    with pytest.raises(ValueError, match="max_relative_l2"):
        tk.CosineL2(min_cosine=1, max_relative_l2=np.inf)


def test_prepacked_expert_keeps_its_layout_identity_even_for_identical_ports():
    standard = backend.WeightLayout.expert("down")
    reordered = backend.WeightLayout.expert("down", wb_order=True)
    assert standard.port == reordered.port
    task = tk.Task(
        name="expert", inputs={"x": tk.Tensor("fp16", SHAPE)}, weights={"down": standard.port}, reference=project
    )
    spec = replace(task.spec(), weight_layouts=(("down", standard.fingerprint),))
    assert task.validate(spec, layouts=(standard,)) == ()
    with pytest.raises(ContractError, match="layout disagrees"):
        task.validate(spec, layouts=(reordered,))
    with pytest.raises(ContractError, match="one WeightLayout"):
        task.validate(spec, layouts=(standard, standard))


def test_positional_only_operands_and_explicit_fp32_samples():
    @tk.kernel
    def positional(x, w, /):
        return tl.linear(x, w)

    plan = positional.plan(SHAPE, weights={"w": WEIGHT})
    spec = plan.spec()
    samples = {"zeros": {"x": np.zeros(SHAPE, dtype="f2"), "w": np.zeros(WEIGHT.shape, dtype="f4")}}
    task = tk.Task.from_plan(plan, samples=samples)
    explicit = tk.Task(
        name=task.name,
        inputs={"x": spec.inputs[0]},
        outputs={"out": spec.output},
        weights={"w": WEIGHT},
        samples=samples,
        reference=lambda x, w: tl.linear(x, w),
    )
    assert task.fixtures.describe() == explicit.fixtures.describe()
    assert task.weights["w"].dtype == "float32"


def test_direct_export_keeps_implementation_selection(monkeypatch, tmp_path):
    plan = project.plan(SHAPE, weights={"matrix": WEIGHT})
    hand = plan.build()
    assert set(dict(hand.source_map).values()) == set(plan.program.results)
    requested = project.plan(SHAPE, out_features=512, implementation="base")
    monkeypatch.setattr(tk.Kernel, "export", lambda entry, *args, **kwargs: entry)
    monkeypatch.setattr(tk.Kernel, "export_case", lambda entry, *args, **kwargs: entry)
    kwargs = dict(cache=tmp_path, out_features=512, implementation="base")
    assert project.export(SHAPE, tmp_path, **kwargs) == requested.build()
    assert project.export_case(SHAPE, (), tmp_path, reference=np.zeros(1), **kwargs) == requested.build()
