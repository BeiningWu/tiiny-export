"""Offline unit and integration tests for dual-track Craft CompilePolicy and joint layout routing."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from tiiny_export.exporters.common.craft import (
    CompilePolicy,
    CraftExportPipeline,
    KernelCandidate,
    PolicyConflictError,
    resolve_kernel_policy,
)


@dataclass(frozen=True)
class _FakeOp:
    label: str

    def verify(self, path: str | Path) -> Path:
        return Path(path).resolve()


def _default_norm_op():
    from tiiny_kernels import kernel
    from tiiny_kernels import language as tl

    @kernel
    def default_head_norm(hidden, weight):
        return tl.rms_norm(hidden, weight, eps=1e-6)

    return default_head_norm.specialize((1, 1, 1024))


class _GenericNormPipeline(CraftExportPipeline):
    """Minimal model-free CraftExportPipeline for testing policy overrides across workers."""

    def kernel_candidates(self) -> tuple[KernelCandidate, ...]:
        return (
            KernelCandidate(
                key="head_norm",
                component="norm",
                supported=True,
                op_factory=_default_norm_op,
            ),
        )

    def build_stage_names(self) -> list[str]:
        import tiiny_ir as tir

        from tiiny_export.exporters.common.craft.kernels import bind_resolved_kernel

        binding = self.kernel_binding("head_norm")
        if binding is None or binding.backend != "tk":
            return []
        _, stage = bind_resolved_kernel(binding)
        graph = tir.GraphBuilder({"hidden": tir.TensorSpec((1, 1, 1024))})
        weight = graph.constant(tir.ConstantBinding("norm.weight", tir.TensorSpec((1024,))))
        program = graph.build(graph.call(stage, graph.inputs[0], weight))
        return [s.name for s in program.following if isinstance(s, tir.ExternalStageV2)]


def test_native_policy_never_invokes_factories_and_returns_empty() -> None:
    calls: list[str] = []

    def boom() -> Any:
        calls.append("called")
        raise AssertionError("op_factory must not run under native policy")

    candidates = (
        KernelCandidate("qkv_2048", "dit_qkv", supported=True, op_factory=boom),
        KernelCandidate("post_2048", "dit_post", supported=True, op_factory=boom),
    )
    resolved = resolve_kernel_policy(candidates, CompilePolicy.native())
    assert resolved.mode == "native"
    assert resolved.selected_kernels == {}
    assert calls == []
    assert not resolved.uses("qkv_2048")
    assert all(d.backend == "hmcc" and d.reason == "native policy" for d in resolved.decisions.values())
    assert CompilePolicy.from_flag(False) == CompilePolicy.native()
    assert CompilePolicy.from_flag(True) == CompilePolicy.optimized()

    with pytest.raises(ValueError, match="does not accept disable or replace"):
        CompilePolicy(mode="native", disable=("qkv_2048",))
    with pytest.raises(ValueError, match="does not accept disable or replace"):
        CompilePolicy(mode="native", replace={"qkv_2048": _FakeOp("custom")})


def test_directed_requires_cascade() -> None:
    candidates = (
        KernelCandidate(
            "dit_sparse_qkv_2048",
            "dit_sparse_qkv",
            supported=False,
            reason="bits=4 != 8",
        ),
        KernelCandidate(
            "sparse_2048",
            "sparse_attention",
            supported=True,
            op_factory=lambda: _FakeOp("sparse"),
            requires=("dit_sparse_qkv_2048",),
        ),
        KernelCandidate(
            "dit_post_2048",
            "dit_post",
            supported=True,
            op_factory=lambda: _FakeOp("post"),
        ),
    )
    resolved = resolve_kernel_policy(candidates, CompilePolicy.optimized())
    assert resolved.decisions["dit_sparse_qkv_2048"].backend == "hmcc"
    assert resolved.decisions["sparse_2048"].backend == "hmcc"
    assert "cascade: required dit_sparse_qkv_2048" in resolved.decisions["sparse_2048"].reason
    assert "bits=4 != 8" in resolved.decisions["sparse_2048"].reason
    assert list(resolved.selected_kernels) == ["dit_post_2048"]

    # Replacing the prerequisite satisfies `requires`.
    satisfied = resolve_kernel_policy(
        candidates,
        CompilePolicy.optimized(replace={"dit_sparse_qkv_2048": _FakeOp("custom_qkv")}),
    )
    assert satisfied.uses("dit_sparse_qkv_2048")
    assert satisfied.decisions["dit_sparse_qkv_2048"].replaced is True
    assert satisfied.uses("sparse_2048")
    assert set(satisfied.selected_kernels) == {"dit_sparse_qkv_2048", "sparse_2048", "dit_post_2048"}


def test_symmetric_layout_group_cascade_and_conflict() -> None:
    candidates = (
        KernelCandidate(
            "qkv_2048",
            "dit_qkv",
            supported=True,
            op_factory=lambda: _FakeOp("qkv"),
            layout_group="kv_hmfp8_2048",
        ),
        KernelCandidate(
            "attn_2048",
            "dense_attention",
            supported=True,
            op_factory=lambda: _FakeOp("attn"),
            layout_group="kv_hmfp8_2048",
        ),
        KernelCandidate(
            "post_2048",
            "dit_post",
            supported=True,
            op_factory=lambda: _FakeOp("post"),
        ),
    )
    disabled = resolve_kernel_policy(candidates, CompilePolicy.optimized(disable=("dit_qkv",)))
    assert disabled.decisions["qkv_2048"].backend == "hmcc"
    assert disabled.decisions["attn_2048"].backend == "hmcc"
    assert "layout_group kv_hmfp8_2048 peer qkv_2048" in disabled.decisions["attn_2048"].reason
    assert list(disabled.selected_kernels) == ["post_2048"]

    with pytest.raises(PolicyConflictError, match="shares layout_group"):
        resolve_kernel_policy(
            candidates,
            CompilePolicy.optimized(disable=("qkv_2048",), replace={"attn_2048": _FakeOp("custom_attn")}),
        )


def test_replace_dsl_plan_conflicts_and_fail_fast() -> None:
    import tiiny_kernels as tk

    @tk.kernel
    def custom_add(x, y):
        return x + y

    dsl_plan = custom_add.plan((1, 128, 128))
    candidates = (
        KernelCandidate("a", "comp_a", supported=True, op_factory=lambda: _FakeOp("a")),
        KernelCandidate(
            "b",
            "comp_b",
            supported=True,
            op_factory=lambda: _FakeOp("b"),
            requires=("a",),
        ),
    )
    replaced = resolve_kernel_policy(candidates, CompilePolicy.optimized(replace={"comp_a": dsl_plan}))
    assert replaced.selected_kernels["a"] is dsl_plan
    assert replaced.decisions["a"].replaced is True
    assert replaced.uses("b")

    # Serialization sanity.
    report = replaced.to_dict()
    assert json.loads(json.dumps(report))["decisions"]["a"]["replaced"] is True
    assert "CompilePolicy(mode=optimized)" in replaced.summary()
    assert "[replaced]" in replaced.summary()

    # Mixed key/component disable+replace conflict.
    with pytest.raises(PolicyConflictError, match="both disable and replace"):
        resolve_kernel_policy(candidates, CompilePolicy.optimized(disable=("comp_a",), replace={"a": _FakeOp("x")}))

    # Replaced candidate depending on disabled prerequisite.
    with pytest.raises(PolicyConflictError, match="requires 'a'"):
        resolve_kernel_policy(candidates, CompilePolicy.optimized(disable=("a",), replace={"b": _FakeOp("x")}))

    # Unknown requires and duplicate keys.
    with pytest.raises(PolicyConflictError, match="unknown key"):
        resolve_kernel_policy(
            (KernelCandidate("x", "cx", supported=True, op_factory=lambda: _FakeOp("x"), requires=("missing",)),),
            CompilePolicy.optimized(),
        )
    with pytest.raises(PolicyConflictError, match="Duplicate"):
        resolve_kernel_policy(
            (
                KernelCandidate("dup", "c", supported=True, op_factory=lambda: _FakeOp("1")),
                KernelCandidate("dup", "c", supported=True, op_factory=lambda: _FakeOp("2")),
            ),
            CompilePolicy.optimized(),
        )

    # Factory exceptions MUST propagate, never silently fall back to hmcc.
    def failing_factory() -> Any:
        raise RuntimeError("broken factory")

    with pytest.raises(RuntimeError, match="broken factory"):
        resolve_kernel_policy(
            (KernelCandidate("bad", "c", supported=True, op_factory=failing_factory),),
            CompilePolicy.optimized(),
        )


def test_craft_export_pipeline_policy_hook(tmp_path: Path) -> None:
    class _DummyPipeline(CraftExportPipeline):
        def kernel_candidates(self) -> tuple[KernelCandidate, ...]:
            return (
                KernelCandidate("k1", "c1", supported=True, op_factory=lambda: _FakeOp("k1")),
                KernelCandidate("k2", "c2", supported=False, reason="shape mismatch"),
            )

    native = _DummyPipeline(model_dir=tmp_path, model_name="dummy")
    assert native.use_tiiny_kernels is False
    assert native.compile_policy == CompilePolicy.native()
    assert native.declare_kernels() == {}
    assert native.resolved_kernel_policy().decisions["k1"].backend == "hmcc"

    opt = _DummyPipeline(model_dir=tmp_path, model_name="dummy", compile_policy=CompilePolicy.optimized())
    assert opt.use_tiiny_kernels is True
    assert list(opt.declare_kernels()) == ["k1"]
    assert opt.resolved_kernel_policy().decisions["k2"].reason == "shape mismatch"


def test_pipeline_dual_track_and_overrides(tmp_path: Path) -> None:
    native = _GenericNormPipeline(model_dir=tmp_path, model_name="generic")
    assert native.declare_kernels() == {}
    assert native.resolved_kernel_policy().decisions["head_norm"].backend == "hmcc"

    opt = _GenericNormPipeline(model_dir=tmp_path, model_name="generic", use_tiiny_kernels=True)
    assert list(opt.declare_kernels()) == ["head_norm"]
    assert opt.resolved_kernel_policy().uses("head_norm")

    disabled = _GenericNormPipeline(
        model_dir=tmp_path,
        model_name="generic",
        compile_policy=CompilePolicy.optimized(disable=("head_norm",)),
    )
    assert disabled.declare_kernels() == {}
    assert disabled.resolved_kernel_policy().decisions["head_norm"].reason == "disabled by policy"

    sentinel = _FakeOp("custom_norm")
    replaced = _GenericNormPipeline(
        model_dir=tmp_path,
        model_name="generic",
        compile_policy=CompilePolicy.optimized(replace={"head_norm": sentinel}),
    )
    assert replaced.declare_kernels() == {"head_norm": sentinel}


def _write_fake_kernel_bundle(
    root: Path,
    spec: Any,
    *,
    symbol: str | None = None,
    recipe_sha256: str | None = None,
    kernel_name: str | None = None,
    rv0_safe: bool = False,
    lut_bytes: bytes | None = None,
) -> Path:
    from tiiny_kernels.xh2.bundle import write_manifest

    root.mkdir(parents=True, exist_ok=True)
    (root / "block.a").write_bytes(b"!<arch>\n")
    if lut_bytes is not None:
        (root / "lut.npy").write_bytes(lut_bytes)
    sym = symbol or f"tk_{spec.name}"
    metadata = spec.metadata(sym)
    if recipe_sha256 is not None:
        metadata["model.json"]["tiiny_kernel"] = {
            "name": kernel_name or spec.name,
            "recipe_sha256": recipe_sha256,
            **({"rv0_safe": True} if rv0_safe else {}),
        }
    write_manifest(root, metadata)
    return root


def test_native_policy_rejects_injected_bundles(tmp_path: Path) -> None:
    with pytest.raises(PolicyConflictError, match="does not accept pre-injected kernel_bundles"):
        CraftExportPipeline(
            model_dir=tmp_path,
            model_name="native",
            use_tiiny_kernels=False,
            kernel_bundles={"k": str(tmp_path / "b")},
        )


def test_worker_preserves_disable_and_replace(tmp_path: Path) -> None:
    pytest.importorskip("tiiny_ir")
    from tiiny_export.exporters.common.craft import pipeline as craft_pipeline
    from tiiny_kernels import kernel
    from tiiny_kernels import language as tl

    base_kwargs = dict(model_dir=tmp_path / "model", model_name="generic")

    # 1. disable=("head_norm",) survives JSON round-trip through _worker_pipeline.
    disabled = _GenericNormPipeline(
        **base_kwargs,
        compile_policy=CompilePolicy.optimized(disable=("head_norm",)),
    )
    assert disabled.prepare_kernels(tmp_path / "cache_dis") == {}
    req_dis = json.loads(json.dumps(disabled.worker_request()))
    worker_dis = craft_pipeline._worker_pipeline(**req_dis)
    assert worker_dis.build_stage_names() == []

    # 2. replace={"head_norm": custom_norm} survives JSON round-trip through _worker_pipeline.
    @kernel
    def custom_head_norm(hidden, weight):
        return tl.rms_norm(hidden, weight, eps=1e-5)

    custom_op = custom_head_norm.specialize((1, 1, 1024))
    fake_bundle = _write_fake_kernel_bundle(
        tmp_path / "custom_bundle",
        custom_op.spec(),
        recipe_sha256="a" * 64,
        kernel_name="custom_head_norm",
    )

    class _PrebuiltCustom:
        def compile(self, cache_dir: Path) -> Path:
            del cache_dir
            return fake_bundle

        def verify(self, path: Path) -> Path:
            return Path(path).resolve()

    replaced = _GenericNormPipeline(
        **base_kwargs,
        compile_policy=CompilePolicy.optimized(replace={"head_norm": _PrebuiltCustom()}),
    )
    resolved = replaced.prepare_kernels(tmp_path / "cache_rep")
    assert resolved == {"head_norm": str(fake_bundle.resolve())}
    req_rep = json.loads(json.dumps(replaced.worker_request()))
    worker_rep = craft_pipeline._worker_pipeline(**req_rep)
    assert worker_rep.build_stage_names() == ["custom_head_norm"]

    # Tampering with bundle recipe_sha256 must fail in _worker_pipeline.
    _write_fake_kernel_bundle(
        fake_bundle,
        _default_norm_op().spec(),
        recipe_sha256="b" * 64,
        kernel_name="head_norm",
    )
    with pytest.raises(ValueError, match="changed after parent resolution"):
        craft_pipeline._worker_pipeline(**req_rep)


def test_preinjected_bundles_freeze_bindings(tmp_path: Path) -> None:
    pytest.importorskip("tiiny_ir")
    from tiiny_export.exporters.common.craft import pipeline as craft_pipeline
    from tiiny_kernels import kernel
    from tiiny_kernels import language as tl
    from tiiny_kernels.xh2.compiler import implementation_key

    class _Prebuilt:
        def __init__(self, path: Path) -> None:
            self.path = path

        def compile(self, cache_dir: Path) -> Path:
            del cache_dir
            return self.path

        def verify(self, path: Path) -> Path:
            return Path(path).resolve()

    base = dict(model_dir=tmp_path / "model", model_name="generic")
    default_kernel = _default_norm_op().build()
    default_bundle = _write_fake_kernel_bundle(
        tmp_path / "default_bundle",
        default_kernel.spec,
        recipe_sha256=implementation_key(default_kernel),
        kernel_name=default_kernel.name,
        rv0_safe=default_kernel.rv0_safe,
    )

    # 1. Native strictly rejects pre-injected kernel_bundles.
    with pytest.raises(PolicyConflictError, match="does not accept pre-injected kernel_bundles"):
        _GenericNormPipeline(**base, use_tiiny_kernels=False, kernel_bundles={"head_norm": str(default_bundle)})

    # 2. Optimized + replace + pre-injected alternate bundle preserves alternate in worker.
    @kernel
    def alternate(hidden, weight):
        return tl.rms_norm(hidden, weight, eps=1e-5)

    alt_bundle = _write_fake_kernel_bundle(
        tmp_path / "alt_bundle",
        alternate.specialize((1, 1, 1024)).spec(),
        recipe_sha256="b" * 64,
        kernel_name="alternate",
    )
    replaced = _GenericNormPipeline(
        **base,
        compile_policy=CompilePolicy.optimized(replace={"head_norm": _Prebuilt(alt_bundle)}),
        kernel_bundles={"head_norm": str(alt_bundle)},
    )
    assert replaced.build_stage_names() == ["alternate"]
    worker = craft_pipeline._worker_pipeline(**json.loads(json.dumps(replaced.worker_request())))
    assert worker.build_stage_names() == ["alternate"]

    # 3. Optimized + disable + pre-injected bundle conflicts immediately.
    dis_conflict = _GenericNormPipeline(
        **base,
        compile_policy=CompilePolicy.optimized(disable=("head_norm",)),
        kernel_bundles={"head_norm": str(default_bundle)},
    )
    with pytest.raises(PolicyConflictError, match="conflicts with CompilePolicy disable"):
        dis_conflict.prepare_kernels()
