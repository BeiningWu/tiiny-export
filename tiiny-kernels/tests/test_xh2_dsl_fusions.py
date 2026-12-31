"""P3 structured TE fusions in the @tk.kernel Python DSL: preset activations, residual add, and gated FFN."""

from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import tiiny_kernels as tk
import tiiny_kernels.language as tl
from tiiny_kernels.xh2 import SimOptions, find_isim_lib, simulate
from tiiny_kernels.xh2.execution import Wait
from tiiny_kernels.xh2.lut import ACTIVATION_PRESETS


@tk.kernel
def linear_gelu(x, w):
    return tl.gelu(tl.linear(x, w))


@tk.kernel
def linear_sigmoid(x, w):
    return tl.sigmoid(tl.linear(x, w))


@tk.kernel
def linear_tanh(x, w):
    return tl.tanh(tl.linear(x, w))


@tk.kernel
def linear_relu(x, w):
    return tl.relu(tl.linear(x, w))


@tk.kernel
def linear_self_res(x, w):
    return tl.linear(x, w) + x


@tk.kernel
def linear_silu_res_permuted(r, w, x):
    return r + tl.silu(tl.linear(x, w))


@tk.kernel
def swiglu_ffn(x, w_gate, w_up, w_down):
    return tl.linear(tl.silu(tl.linear(x, w_gate)) * tl.linear(x, w_up), w_down)


@tk.kernel
def geglu_ffn_commuted(w_down, w_up, x, w_gate):
    return tl.linear(tl.linear(x, w_up) * tl.gelu(tl.linear(x, w_gate)), w_down)


_ACT_KERNELS = {
    "gelu": linear_gelu,
    "sigmoid": linear_sigmoid,
    "tanh": linear_tanh,
    "relu": linear_relu,
}

SHAPE = (1, 512, 1280)
SELF_SHAPE = (1, 512, 2048)
W_512 = tk.WeightSpec.linear(1280, 512)
W_SELF = tk.WeightSpec.linear(2048, 2048)
INTER = 2560
W_GATE = tk.WeightSpec.linear(1280, INTER)
W_UP = tk.WeightSpec.linear(1280, INTER)
W_DOWN = tk.WeightSpec.linear(INTER, 1280)


def _require_isim() -> None:
    if not shutil.which("hdplc++"):
        pytest.skip("Requires HDPL")
    pytest.importorskip("tiiny_ir")
    try:
        find_isim_lib()
    except FileNotFoundError:
        pytest.skip("Requires ISIM")


def _metrics(actual: np.ndarray, expected: np.ndarray) -> tuple[float, float]:
    a = actual.astype("f8").ravel()
    b = expected.astype("f8").ravel()
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    rel = float(np.linalg.norm(a - b) / np.linalg.norm(b))
    return cos, rel


@pytest.mark.parametrize("act", [p for p in ACTIVATION_PRESETS if p != "silu"])
def test_linear_preset_activations_plan_and_emit(act: str) -> None:
    fn = _ACT_KERNELS[act]
    plan = fn.plan(SHAPE, weights={"w": W_512})
    assert plan.implementation == "base"
    assert plan.variant == f"base_sdk_pack_{act}"
    desc = plan.describe()
    assert desc["resources"]["sm_regions"]["output"]["phases"] == ["project", act, "store"]
    nodes = {row["op"]: row["id"] for row in desc["expressions"]}
    act_op = "maximum" if act == "relu" else act
    assert desc["command_sources"] == {"TE": nodes["linear"], "NL_FP": nodes[act_op]}
    assert plan.execution.summary()["groups"]["nl"] == 1
    kernel = plan.build()
    assert kernel.lut is not None and kernel.spec.lut_header["total_size"] == 768
    assert kernel.spec == plan.spec()
    with pytest.raises(ValueError, match="RAW"):
        replace(plan.execution, events=tuple(e for e in plan.execution.events if e != Wait(act)))


def test_linear_residual_plan_permuted_and_self_residual() -> None:
    self_plan = linear_self_res.plan(SELF_SHAPE, weights={"w": W_SELF})
    assert self_plan.implementation == "base"
    assert self_plan.variant == "base_sdk_pack_residual"
    assert self_plan.input_names == ("x",)
    assert len(self_plan.spec().inputs) == 1
    assert self_plan.spec().output.shape == SELF_SHAPE
    self_desc = self_plan.describe()
    assert self_desc["resources"]["sm_regions"]["output"]["phases"] == ["project", "residual", "store"]
    assert "VEC_ADD_SUB" in self_desc["command_sources"]
    self_kernel = self_plan.build()
    self_header = dict(self_kernel.generated_headers)["linear_config_gen.h"]
    assert "unsigned Hidden = 0u;" in self_header and "unsigned Residual = 0u;" in self_header
    assert "Tile::add_residual(ctx, ctx.variableMemSpaces[Slots::Residual]);" in self_kernel.source

    perm_plan = linear_silu_res_permuted.plan(
        {"x": SHAPE, "w": W_512.shape, "r": (1, 512, 512)},
        weights={"w": W_512},
    )
    assert perm_plan.input_names == ("r", "x")
    assert perm_plan.spec().inputs[0].shape == (1, 512, 512)
    assert perm_plan.spec().inputs[1].shape == SHAPE
    assert perm_plan.variant == "base_sdk_pack_silu_residual"
    perm_desc = perm_plan.describe()
    assert perm_desc["resources"]["sm_regions"]["output"]["phases"] == ["project", "silu", "residual", "store"]
    assert set(perm_desc["command_sources"]) == {"TE", "NL_FP", "VEC_ADD_SUB"}
    perm_kernel = perm_plan.build()
    perm_header = dict(perm_kernel.generated_headers)["linear_config_gen.h"]
    assert "unsigned Hidden = 1u;" in perm_header and "unsigned Residual = 0u;" in perm_header
    assert "Tile::Input::load<Config::Rows>(ctx, ctx.variableMemSpaces[Slots::Hidden]);" in perm_kernel.source
    assert "Tile::add_residual(ctx, ctx.variableMemSpaces[Slots::Residual]);" in perm_kernel.source
    lines = perm_kernel.source.splitlines()
    mapped = {node: lines[line - 1] for line, node in perm_kernel.source_map}
    assert "Tile::add_residual" in mapped[perm_desc["command_sources"]["VEC_ADD_SUB"]]

    with pytest.raises(ValueError, match="in_features == out_features"):
        linear_self_res.plan(SHAPE, weights={"w": W_512})
    with pytest.raises(ValueError, match="residual 'r' must have shape"):
        linear_silu_res_permuted.plan({"x": SHAPE, "w": W_512.shape, "r": SHAPE})
    with pytest.raises(ValueError, match="cannot fuse"):
        linear_self_res.plan(SELF_SHAPE, weights={"w": W_SELF}, implementation="stream_gemm_w8")


def test_ffn_dsl_plan_edit_candidates_and_task() -> None:
    weights = {"w_gate": W_GATE, "w_up": W_UP, "w_down": W_DOWN}
    plan = swiglu_ffn.plan(SHAPE, weights=weights)
    assert plan.implementation == "fused_ffn"
    assert plan.input_names == ("x",)
    assert [name for name, _ in plan.weight_layouts] == ["w_gate", "w_up", "w_down"]
    assert plan.execution is not None
    desc = plan.describe()
    assert desc["weights"] == {k: v.to_dict() for k, v in weights.items()}
    assert set(desc["command_sources"]) == {"NL_FP", "VEC_MUL"}
    assert desc["schedule"]["engine"] == "ffn"

    # Commuted multiply + arbitrary parameter order.
    comm = geglu_ffn_commuted.plan(
        {"x": SHAPE, "w_gate": W_GATE.shape, "w_up": W_UP.shape, "w_down": W_DOWN.shape},
        weights=weights,
    )
    assert comm.input_names == ("x",)
    assert [name for name, _ in comm.weight_layouts] == ["w_gate", "w_up", "w_down"]
    assert comm.variant.startswith("gelu_")
    recipe = comm.build()
    assert recipe.spec == comm.spec()
    assert recipe.sm_layout is comm.sm_layout
    assert recipe.execution is comm.execution
    resources = comm.describe()["resources"]
    assert resources["sm_completed_before"] == [list(edge) for edge in comm.sm_layout.completed_before]
    assert resources["sm_bytes_per_tile"] == comm.sm_layout.high_water

    # Schedule edit & candidate exploration.
    edited = plan.edit(prefetch="AfterGather", slots="Separate")
    assert edited.parameters["prefetch"] == "AfterGather"
    assert edited.parameters["slots"] == "Separate"
    assert edited.spec() == plan.spec()
    cands = plan.candidates()
    assert cands and all(isinstance(c, tk.FfnSchedule) for c in cands)

    # Task & pack_weights integration.
    rng = np.random.default_rng(7)
    x = rng.normal(size=SHAPE).astype("f2")
    wg = rng.normal(0, 0.02, W_GATE.shape).astype("f2")
    wu = rng.normal(0, 0.02, W_UP.shape).astype("f2")
    wd = rng.normal(0, 0.02, W_DOWN.shape).astype("f2")
    packed = plan.pack_weights({"w_gate": wg, "w_up": wu, "w_down": wd})
    assert set(packed) == {"w_gate", "w_up", "w_down"}
    task = tk.Task.from_plan(
        plan,
        samples={"s0": dict(x=x, w_gate=wg, w_up=wu, w_down=wd)},
        accuracy=tk.CosineL2(min_cosine=0.995, max_relative_l2=0.05),
    )
    assert set(task.weight_specs) == {"w_gate", "w_up", "w_down"}
    assert task.plan(swiglu_ffn).spec() == plan.spec()
    assert task.plan(plan.build()).spec == plan.spec()

    # Negative checks: W4 rejected, mismatched shape rejected, out_features rejected.
    with pytest.raises(ValueError, match="Unsupported SSFP4"):
        swiglu_ffn.plan(SHAPE, weights={**weights, "w_gate": tk.WeightSpec.linear(1280, INTER, bits=4)})
    with pytest.raises(ValueError, match="gate/up weights must have shape"):
        swiglu_ffn.plan({"x": SHAPE, "w_gate": (INTER, 1280), "w_up": (INTER + 256, 1280), "w_down": (1280, INTER)})
    with pytest.raises(ValueError, match="down weight must have shape"):
        swiglu_ffn.plan({"x": SHAPE, "w_gate": (INTER, 1280), "w_up": (INTER, 1280), "w_down": (1024, INTER)})
    with pytest.raises(ValueError, match="out_features"):
        swiglu_ffn.plan(SHAPE, weights=weights, out_features=1280)


def test_linear_slot_validation_rejects_invalid_indices() -> None:
    from tiiny_kernels.ops.linear import LinearProblem, resolve_linear
    from tiiny_kernels.ops.linear.base import build_base
    from tiiny_kernels.ops.linear.projection import Projection

    prob = LinearProblem(256, 2048, 2048)
    with pytest.raises(ValueError, match="residual_index must be specified explicitly"):
        resolve_linear(prob, residual=True, input_index=1)
    with pytest.raises(ValueError, match="Residual input indices must be"):
        resolve_linear(prob, residual=True, input_index=1, residual_index=1)
    with pytest.raises(ValueError, match="Non-residual Linear requires"):
        resolve_linear(prob, residual=False, input_index=1)
    with pytest.raises(ValueError, match="Non-residual Linear requires"):
        resolve_linear(prob, residual=False, input_index=0, residual_index=0)
    with pytest.raises(ValueError, match="int"):
        resolve_linear(prob, residual=True, input_index=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="int"):
        resolve_linear(prob, residual=True, input_index=0, residual_index=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Residual input indices must be"):
        resolve_linear(prob, residual=True, input_index=-1, residual_index=0)
    with pytest.raises(ValueError, match="Residual input indices must be"):
        resolve_linear(prob, residual=True, input_index=0, residual_index=2)

    op = Projection(prob, residual=True)
    with pytest.raises(ValueError, match="Residual input indices must be"):
        op.weighted_spec(input_index=1, residual_index=1)
    valid_spec = op.weighted_spec(input_index=0, residual_index=1)
    with pytest.raises(ValueError, match="residual_index must be specified explicitly"):
        build_base(op, valid_spec, input_index=1)


def test_relu_source_line_lut_isolation_and_ffn_constraints() -> None:
    from tiiny_kernels.ops.ffn.fused import FusedSwiGLUOp, FusedSwiGLUProblem, default_ffn_schedule
    from tiiny_kernels.xh2.lut import preset_table

    # ReLU NL_FP node keeps its Python source line.
    relu_plan = linear_relu.plan(SHAPE, weights={"w": W_512})
    relu_desc = relu_plan.describe()
    nl_id = relu_desc["command_sources"]["NL_FP"]
    nl_expr = next(row for row in relu_desc["expressions"] if row["id"] == nl_id)
    assert isinstance(nl_expr["line"], int) and nl_expr["line"] > 0

    # Mutating one preset_table descriptor must not poison subsequent calls.
    _, meta1 = preset_table("gelu")
    original_hash = meta1["headers"][0]["hash"]
    meta1["headers"][0]["hash"] = 0
    _, meta2 = preset_table("gelu")
    assert meta2["headers"][0]["hash"] == original_hash

    # Mutating exported spec.metadata() must not mutate spec.lut_header or plan_id.
    gelu_plan = linear_gelu.plan(SHAPE, weights={"w": W_512})
    original_id = gelu_plan.describe()["plan_id"]
    exported_meta = gelu_plan.spec().metadata("sym")
    exported_meta["model.json"]["Model"]["kernels"][0]["constants"][0]["hash"] = 0
    assert gelu_plan.spec().lut_header["headers"][0]["hash"] == original_hash
    assert gelu_plan.describe()["plan_id"] == original_id

    # Raw Kernel weight resolution covers linear_padded (H3 to_out) and shared_* layouts.
    from tiiny_kernels.evaluation.weights import resolve_weights
    from tiiny_kernels.spec import KernelSpecV2, Port
    from tiiny_kernels.xh2.weights import WeightLayout

    padded_layout = WeightLayout.linear_padded(7168, 5376)
    padded_spec = KernelSpecV2(
        name="padded_proj",
        inputs=(Port((1, 512, 7168), "256C", (1, 1, 256)),),
        outputs=(Port((1, 512, 5376), "256C", (1, 1, 256)),),
        weights=(("to_out", padded_layout.port),),
        weight_layouts=(("to_out", padded_layout.fingerprint),),
    )
    resolved = resolve_weights(
        {"to_out": Port((5376, 7168), "ND", (1, 1))},
        {"to_out": padded_layout.weight_spec},
        padded_spec,
    )
    assert resolved == (("to_out", padded_layout),)

    # FFN planning rejects shapes whose full-width WeightLayout exceeds FIELD_DMA_LIMIT.
    w_gate_big = tk.WeightSpec.linear(8192, 16384)
    w_down_big = tk.WeightSpec.linear(16384, 8192)
    with pytest.raises(ValueError, match="field DMA limit"):
        swiglu_ffn.plan((1, 512, 8192), weights={"w_gate": w_gate_big, "w_up": w_gate_big, "w_down": w_down_big})

    # FFN SM high-water mark accounts for initial PackInput staging (2,097,152 B for 512x8192x2560, stripe=256).
    prob = FusedSwiGLUProblem(512, 8192, 2560)
    sched = default_ffn_schedule(prob, stripe=256, gate_parts=2, down_parts=4, prefetch="AfterGather", slots="Reset")
    op = FusedSwiGLUOp(prob, sched)
    regions = {r.name: r for r in op.execution.regions}
    assert "input_staging" in regions
    assert regions["input_staging"].offset + regions["input_staging"].size == 2_097_152
    ffn_plan = swiglu_ffn.plan(
        (1, 512, 8192),
        weights={
            "w_gate": tk.WeightSpec.linear(8192, 2560),
            "w_up": tk.WeightSpec.linear(8192, 2560),
            "w_down": tk.WeightSpec.linear(2560, 8192),
        },
        schedule=tk.FfnSchedule(stripe=256, gate_parts=2, down_parts=4, prefetch="AfterGather", slots="Reset"),
    )
    assert ffn_plan.describe()["resources"]["sm_bytes_per_tile"] == 2_097_152


def test_isim_dsl_fusions_strict_hazard(tmp_path: Path) -> None:
    _require_isim()
    rng = np.random.default_rng(123)
    opts = SimOptions(extra_env={"RUN_ON_SUBTARGET": "2"}, check_sm_hazard=2, timeout_ms=240000)

    x = rng.normal(0, 0.5, SHAPE).astype("f2")
    x_self = rng.normal(0, 0.5, SELF_SHAPE).astype("f2")
    w512 = rng.normal(0, 0.02, W_512.shape).astype("f2")
    w_self = rng.normal(0, 0.02, W_SELF.shape).astype("f2")
    r512 = rng.normal(0, 0.3, (1, 512, 512)).astype("f2")

    # 1. tl.gelu(tl.linear(x, w))
    p_gelu = linear_gelu.plan(SHAPE, weights={"w": W_512})
    res = simulate(p_gelu.build(), (x,), weights=p_gelu.pack_weights({"w": w512}), cache=tmp_path, options=opts)
    assert res.returncode == 0, res.format_report()
    cos, rel = _metrics(res.outputs[0], linear_gelu(x, w512))
    assert cos >= 0.999 and rel <= 0.03, f"linear_gelu: cos={cos}, rel={rel}"

    # 2. r + tl.silu(tl.linear(x, w)) (permuted parameters)
    p_res = linear_silu_res_permuted.plan(SHAPE, weights={"w": W_512})
    res = simulate(p_res.build(), (r512, x), weights=p_res.pack_weights({"w": w512}), cache=tmp_path, options=opts)
    assert res.returncode == 0, res.format_report()
    cos, rel = _metrics(res.outputs[0], linear_silu_res_permuted(r512, w512, x))
    assert cos >= 0.999 and rel <= 0.03, f"linear_silu_res_permuted: cos={cos}, rel={rel}"

    # 3. tl.linear(x, w) + x (self-residual)
    p_self = linear_self_res.plan(SELF_SHAPE, weights={"w": W_SELF})
    res = simulate(p_self.build(), (x_self,), weights=p_self.pack_weights({"w": w_self}), cache=tmp_path, options=opts)
    assert res.returncode == 0, res.format_report()
    cos, rel = _metrics(res.outputs[0], linear_self_res(x_self, w_self))
    assert cos >= 0.999 and rel <= 0.03, f"linear_self_res: cos={cos}, rel={rel}"

    # 4. Fused SwiGLU FFN and GeGLU FFN (commuted, permuted)
    wg = rng.normal(0, 0.02, W_GATE.shape).astype("f2")
    wu = rng.normal(0, 0.02, W_UP.shape).astype("f2")
    wd = rng.normal(0, 0.02, W_DOWN.shape).astype("f2")
    ffn_weights = {"w_gate": W_GATE, "w_up": W_UP, "w_down": W_DOWN}
    ffn_data = {"w_gate": wg, "w_up": wu, "w_down": wd}

    p_swi = swiglu_ffn.plan(SHAPE, weights=ffn_weights)
    res = simulate(p_swi.build(), (x,), weights=p_swi.pack_weights(ffn_data), cache=tmp_path, options=opts)
    assert res.returncode == 0, res.format_report()
    cos, rel = _metrics(res.outputs[0], swiglu_ffn(x, wg, wu, wd))
    assert cos >= 0.999 and rel <= 0.03, f"swiglu_ffn: cos={cos}, rel={rel}"

    p_ge = geglu_ffn_commuted.plan(SHAPE, weights=ffn_weights)
    res = simulate(p_ge.build(), (x,), weights=p_ge.pack_weights(ffn_data), cache=tmp_path, options=opts)
    assert res.returncode == 0, res.format_report()
    cos, rel = _metrics(res.outputs[0], geglu_ffn_commuted(wd, wu, x, wg))
    assert cos >= 0.999 and rel <= 0.03, f"geglu_ffn_commuted: cos={cos}, rel={rel}"
