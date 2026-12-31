"""CPU unit tests for shared Craft tiiny-kernels lifecycle, caching, and sparse stage helpers."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest


def test_craft_reuse_tracks_enabled_kernel_inputs(tmp_path, monkeypatch):
    from tiiny_export.exporters.common.component_spec import CraftBuildGroup
    from tiiny_export.exporters.common.craft import build

    library = tmp_path / "tiiny_kernels"
    model = tmp_path / "model"
    bundle = tmp_path / "override"
    custom = tmp_path / "custom"
    for folder in (library, model, bundle, custom):
        folder.mkdir()
    files = [
        library / "rows.py",
        library / "entry.cpp",
        library / "tile.h",
        library / "lut.npy",
        model / "custom.hpp",
        custom / "definitions.inc",
        tmp_path / "extra.a",
        bundle / "block.a",
    ]
    for path in files:
        path.write_bytes(b"old")
    (bundle / "checksums.json").write_text("{}")
    location = SimpleNamespace(submodule_search_locations=[str(library)])
    monkeypatch.setattr(build.importlib.util, "find_spec", lambda name: location if name == "tiiny_kernels" else None)
    monkeypatch.setattr(build.inspect, "getfile", lambda cls: str(model / "exporter.py"))
    group = CraftBuildGroup(
        "llm",
        ("llm",),
        lambda: None,
        params={"use_tiiny_kernels": True, "kernel_bundles": {"custom": str(bundle)}},
        kernel_dependencies=(custom, tmp_path / "extra.a"),
    )
    plain = CraftBuildGroup("vision", ("vision",), lambda: None, params={"use_tiiny_kernels": False})
    run = SimpleNamespace(directory=tmp_path, document={}, save=lambda: None, notify=lambda *a, **kw: None)
    monkeypatch.setattr(build, "current_run", lambda: run)
    monkeypatch.setattr(build, "validate_craft_component", lambda *args: [])
    monkeypatch.setattr(build, "craft_request", lambda *args: {})
    exporter = SimpleNamespace(
        _skip_export=False,
        _skip_compile=False,
        _reuse_craft_stages=True,
        _build_component_specs=lambda: [SimpleNamespace(name="llm")],
        _wait_all_tasks=lambda *a: pytest.fail("unexpected compilation"),
    )
    saved = build._build_fingerprint(exporter, group)
    disabled = build._build_fingerprint(exporter, plain)
    exporter.artifact_registry = SimpleNamespace(get_craft_component=lambda name: {"build_fingerprint": saved})
    (library / "__pycache__").mkdir()
    (library / "__pycache__" / "rows.pyc").write_bytes(b"ignored")
    build.run_craft_group(exporter, group)
    assert run.document.pop("reused_stages") == ["llm"]

    class Rebuild(Exception):
        pass

    def start_compilation(*args):
        raise Rebuild

    exporter._wait_all_tasks = start_compilation
    for path in files:
        original = path.stat()
        path.write_bytes(b"new")
        os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns))
        with pytest.raises(Rebuild):
            build.run_craft_group(exporter, group)
        assert build._build_fingerprint(exporter, plain) == disabled
        path.write_bytes(b"old")
        assert build._build_fingerprint(exporter, group) == saved
    assert not run.document
    monkeypatch.setattr(build.importlib.util, "find_spec", lambda name: None)
    assert build._build_fingerprint(exporter, plain) == disabled
    with pytest.raises(ModuleNotFoundError, match="tiiny_kernels"):
        build.run_craft_group(exporter, group)


@dataclass(frozen=True)
class _FakeKernelOp:
    name: str
    tag: str
    calls: list[str]

    def __hash__(self) -> int:
        return hash((self.name, self.tag))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _FakeKernelOp) and (self.name, self.tag) == (other.name, other.tag)

    def compile(self, cache: str | Path) -> Path:
        self.calls.append(f"compile:{self.name}:{self.tag}")
        out = Path(cache) / f"{self.name}_{self.tag}"
        out.mkdir(parents=True, exist_ok=True)
        (out / "checksums.json").write_text("{}")
        return out

    def verify(self, directory: str | Path) -> Path:
        self.calls.append(f"verify:{self.name}:{self.tag}")
        return Path(directory).resolve()


def test_craft_cache_layout_tiiny_kernels(tmp_path: Path) -> None:
    from tiiny_export.exporters.common.craft.pipeline import CraftCacheLayout

    layout = CraftCacheLayout.from_dir(tmp_path / "craft_cache")
    assert layout.tiiny_kernels == (tmp_path / "craft_cache" / "tiiny_kernels").resolve()


def test_resolve_kernel_ops_deduplicates_and_verifies_overrides(tmp_path: Path) -> None:
    from tiiny_export.exporters.common.craft.kernels import resolve_kernel_ops

    calls: list[str] = []
    op_a = _FakeKernelOp("tiled", "1024", calls)
    op_a_dup = _FakeKernelOp("tiled", "1024", calls)
    op_b = _FakeKernelOp("gather", "512", calls)
    override_dir = tmp_path / "override_gather"
    override_dir.mkdir()

    resolved = resolve_kernel_ops(
        {"attn_512": op_a, "attn_1024": op_a_dup, "gather_512": op_b},
        cache_dir=tmp_path / "flat_cache",
        overrides={"gather_512": override_dir},
    )
    assert resolved["attn_512"] == resolved["attn_1024"]
    assert resolved["gather_512"] == str(override_dir.resolve())
    assert calls == ["compile:tiled:1024", "verify:gather:512"]


def test_craft_deduplicates_factories_and_lut_recipes(tmp_path, monkeypatch):
    import tiiny_kernels as tk
    from tiiny_export.exporters.common.craft.kernels import resolve_kernel_ops
    from tiiny_kernels import language as tl

    def make(eps):
        @tk.kernel
        def normalize(x, w):
            return tl.rms_norm(x, w, eps=eps)

        return normalize.specialize((1, 1, 128))

    @tk.kernel
    def nonlinear(x):
        return tl.tanh(x)

    calls = []

    def compile_recipe(self, cache, *, debug=False, strict_odr=False):
        assert not debug and not strict_odr
        calls.append(self.name)
        return cache / self.key([])

    monkeypatch.setattr(tk.Kernel, "compile", compile_recipe)
    assert make(1e-6) == make(1e-6) != make(1e-5)
    ops = {"a": make(1e-6), "b": make(1e-6), "c": make(1e-5)}
    ops.update({key: nonlinear.build((1, 1, 128)) for key in ("d", "e")})
    result = resolve_kernel_ops(ops, cache_dir=tmp_path)
    assert result["a"] == result["b"] != result["c"]
    assert result["d"] == result["e"]
    assert calls == ["normalize", "normalize", "nonlinear"]
    with pytest.raises(TypeError, match="specialize"):
        resolve_kernel_ops({"raw": nonlinear}, cache_dir=tmp_path)


def test_worker_request_pins_parent_kernel_bundles(tmp_path, monkeypatch):
    from tiiny_export.exporters.common.craft import pipeline

    class Pipeline(pipeline.CraftExportPipeline):
        def declare_kernels(self):
            return {"blend": _FakeKernelOp("blend", "v1", [])}

    from tiiny_export.exporters.common.craft import worker

    monkeypatch.setattr(worker, "_load_pipeline_class", lambda name: Pipeline)
    parent = Pipeline(model_dir=tmp_path, model_name="model", use_tiiny_kernels=True)
    resolved = parent.prepare_kernels(tmp_path / "kernels")
    request = json.loads(json.dumps(parent.worker_request()))
    assert pipeline._worker_pipeline(**request).resolved_kernels() == resolved
    (Path(resolved["blend"]) / "checksums.json").write_text('{"block.a": "different"}')
    for payload in (request, parent.worker_request()):
        with pytest.raises(ValueError, match="changed after parent resolution.*blend"):
            pipeline._worker_pipeline(**payload)
    request["pipeline_kwargs"]["kernel_bundles"] = {}
    with pytest.raises(ValueError, match="changed after parent resolution.*blend"):
        pipeline._worker_pipeline(**request)


def test_pipeline_kernel_lifecycle_and_worker_kwargs(tmp_path: Path) -> None:
    from tiiny_export.exporters.common.craft.pipeline import CraftCacheLayout, CraftExportPipeline

    class NonKernelPipeline(CraftExportPipeline):
        pass

    plain = NonKernelPipeline(model_dir=tmp_path, model_name="plain")
    assert plain.worker_kwargs() == {"model_dir": str(tmp_path.resolve()), "model_name": "plain"}

    calls: list[str] = []

    class KernelPipeline(CraftExportPipeline):
        def __init__(
            self,
            *,
            model_dir: str | Path,
            model_name: str,
            use_tiiny_kernels: bool = False,
            kernel_cache_dir: str | Path | None = None,
            kernel_bundles: dict[str, str] | None = None,
        ) -> None:
            super().__init__(
                model_dir=model_dir,
                model_name=model_name,
                use_tiiny_kernels=use_tiiny_kernels,
                kernel_cache_dir=kernel_cache_dir,
                kernel_bundles=kernel_bundles,
            )

        def declare_kernels(self) -> dict[str, Any]:
            return {"k1": _FakeKernelOp("op", "v1", calls)}

        def worker_kwargs(self) -> dict[str, Any]:
            return {
                **super().worker_kwargs(),
                "use_tiiny_kernels": self.use_tiiny_kernels,
                "kernel_cache_dir": self.kernel_cache_dir,
            }

        def build_graphs(self) -> list[Any]:
            return []

    # __init__ never compiles.
    pipe = KernelPipeline(model_dir=tmp_path, model_name="kmodel", use_tiiny_kernels=True)
    assert calls == []
    assert "kernel_bundles" not in pipe.worker_kwargs()
    assert pipe.resolved_kernels() == {}
    assert calls == []

    # _prepare_specs_and_resolvers prepares kernels automatically using cache.tiiny_kernels.
    cache = CraftCacheLayout.from_dir(tmp_path / "cache")
    with pytest.raises(ValueError, match="no graphs"):
        pipe._prepare_specs_and_resolvers(cache=cache)
    assert calls == ["compile:op:v1"]
    assert pipe.kernel_bundle("k1") == str((cache.tiiny_kernels / "op_v1").resolve())

    # Worker reconstruction carries kernel_bundles, verifies existing dirs, and performs zero compilation.
    worker_kwargs = json.loads(json.dumps(pipe.worker_kwargs()))
    assert worker_kwargs["kernel_bundles"] == {"k1": str((cache.tiiny_kernels / "op_v1").resolve())}
    worker = KernelPipeline(**worker_kwargs)
    assert worker.kernel_bundle("k1") == str((cache.tiiny_kernels / "op_v1").resolve())
    assert calls == ["compile:op:v1", "verify:op:v1"]

    # Native policy strictly rejects pre-injected kernel_bundles.
    from tiiny_export.exporters.common.craft.policy import PolicyConflictError

    with pytest.raises(PolicyConflictError, match="does not accept pre-injected kernel_bundles"):
        KernelPipeline(
            model_dir=tmp_path,
            model_name="ov_off",
            use_tiiny_kernels=False,
            kernel_bundles={"k1": str(tmp_path / "override_k1")},
        )

    # worker_request() rejects unprepared optimized pipelines with pending kernels.
    unprepared = KernelPipeline(model_dir=tmp_path, model_name="unprepared", use_tiiny_kernels=True)
    with pytest.raises(ValueError, match="prepare_kernels"):
        unprepared.worker_request()

    # Prepared empty kernel dict is still forwarded in worker_kwargs when use_tiiny_kernels=True.
    class EmptyKernelPipeline(KernelPipeline):
        def declare_kernels(self) -> dict[str, Any]:
            return {}

    empty_pipe = EmptyKernelPipeline(model_dir=tmp_path, model_name="empty", use_tiiny_kernels=True)
    assert empty_pipe.prepare_kernels(cache.tiiny_kernels) == {}
    assert empty_pipe.worker_kwargs()["kernel_bundles"] == {}


def test_aligned_attention_capacity() -> None:
    from tiiny_export.exporters.common.craft.kernels import aligned_attention_capacity

    assert aligned_attention_capacity(31232) == 31744
    assert aligned_attention_capacity(124928) == 124928
    with pytest.raises(ValueError):
        aligned_attention_capacity(0)


def test_prefix_pack_and_split_kv_op_factories(monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tiiny-kernels"))
    from tiiny_export.exporters.common.craft.kernels import (
        PrefixPackKernelDirs,
        SplitKvKernelDirs,
        prefix_pack_ops,
        split_kv_ops,
    )

    p_ops = prefix_pack_ops(kv_heads=8, prefix_capacity=1536, include_k_mean=True, key_prefix="pf")
    assert sorted(p_ops) == ["pf_k", "pf_k_mean", "pf_v"]
    assert p_ops["pf_k"].out_capacity == 2048
    assert p_ops["pf_k"].axis == 3 and p_ops["pf_v"].axis == 2

    s_dense = split_kv_ops(
        heads=32, kv_heads=8, q_capacity=1024, prefix_capacity=1536, mask_in_capacity=2560, sparse=False
    )
    assert sorted(s_dense) == ["split_kv_attn", "split_kv_mask"]
    assert s_dense["split_kv_attn"].name == "split_kv_tiled_attention"

    s_sparse = split_kv_ops(
        heads=32, kv_heads=32, q_capacity=1024, prefix_capacity=1536, mask_in_capacity=2560, sparse=True
    )
    assert s_sparse["split_kv_attn"].name == "split_kv_sparse_attention"

    assert PrefixPackKernelDirs(prefix_k="k", prefix_v="v").prefix_k_mean is None
    assert SplitKvKernelDirs(mask="m", attention="a").attention == "a"


@pytest.mark.parametrize("mean_tiles", [(128, 1024), (256, 1024), (256, 512)])
def test_common_routing_scores_stage_validation(mean_tiles: tuple[int, int]) -> None:
    pytest.importorskip("tiiny_ir")
    from tiiny_export.exporters.common.craft.attention import RoutingScoresStage, SparseAttentionReferenceStage

    stage = RoutingScoresStage(heads=32, capacity=4096, width=128, mean_tiles=mean_tiles, score_cols=128)
    assert stage.kv_blocks == 4
    assert stage.q_pairs == 6

    ref = SparseAttentionReferenceStage(heads=32, width=128, capacity=4096)
    assert ref.head_tile == 4

    with pytest.raises(ValueError, match="4-head groups"):
        RoutingScoresStage(heads=30, capacity=4096, width=128, mean_tiles=mean_tiles)


def test_fused_attention_graph_matches_runtime_port_map_abi(monkeypatch) -> None:
    tir = pytest.importorskip("tiiny_ir")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tiiny_export" / "vendor" / "tiiny_example"))

    from tiiny_example.common.runtime.ports import PortMap

    from tiiny_export.exporters.common.craft.llm import fused_attention_graph
    from tiiny_kernels.spec import KernelSpecV2, Port

    def _spec_to_port_entry(arg) -> list[Any]:
        spec = arg.spec
        entry: dict[str, Any] = {"shape": list(spec.shape), "dtype": spec.dtype}
        if getattr(spec, "role", None) is not None:
            entry["role"] = spec.role
        if getattr(spec, "pack_axis", None) is not None:
            entry["pack_axis"] = spec.pack_axis
            entry["packing"] = {"axis": spec.pack_axis}
        return [arg.name, entry]

    def _as_port_map(program) -> PortMap:
        dataflow = program.dataflow
        assert dataflow.result_names == ("logits",)
        graph_inputs = [_spec_to_port_entry(arg) for arg in dataflow.arguments]
        graph_results = list(dataflow.result_names)
        return PortMap(
            {
                "graph_inputs": graph_inputs,
                "graph_results": graph_results,
                "inputs": [f"arg{i}" for i in range(len(graph_inputs))],
                "outputs": [f"out{i}" for i in range(len(graph_results))],
            }
        )

    hidden = tir.TensorSpec((1, 1, 1024))
    length = tir.TensorSpec((1,), "int32")

    # 1. Packed HMFP8 attention graph with FP16 v_tail_i (no mask).
    k_port = Port((1, 4, 2048, 128), "128C", (1, 1, 1, 128), dtype="int8", axis=3, cache_role="k")
    v_port = Port((1, 4, 2048, 128), "128C", (1, 1, 64, 128), dtype="int8", axis=2, cache_role="v")
    tail_port = Port((1, 4, 64, 128), "128C", (1, 1, 1, 128), dtype="float16", cache_role="v_tail")
    packed_spec = KernelSpecV2(
        name="packed_attn",
        inputs=(Port((1, 1, 1024), "128C", (1, 1, 128)), k_port, v_port, tail_port),
        outputs=(Port((1, 1, 1024), "128C", (1, 1, 128)),),
        writable_inputs=(1, 2, 3),
    )
    builder, caches = fused_attention_graph(hidden, length, packed_spec, num_layers=2)
    assert len(caches) == 2 and all(len(layer) == 3 for layer in caches)
    packed_ports = _as_port_map(builder.build({"logits": builder.inputs[0]}))
    assert packed_ports.logical_inputs == ("hidden", "valid", "current")
    assert packed_ports.logical_outputs == ("logits",)
    assert packed_ports.explicit_kv is True
    assert packed_ports.rollback_alignment == 64

    # 2. FP16 sliding attention graph with explicit attention_mask (no v_tail).
    fp16_cache = Port((1, 8, 1024, 256), "128C", (1, 1, 1, 128), dtype="float16")
    sliding_spec = KernelSpecV2(
        name="sliding_attn",
        inputs=(Port((1, 1, 1024), "128C", (1, 1, 128)), fp16_cache, fp16_cache),
        outputs=(Port((1, 1, 1024), "128C", (1, 1, 128)),),
        writable_inputs=(1, 2),
    )
    mask = tir.TensorSpec((1, 1, 1, 1024))
    builder_s, caches_s = fused_attention_graph(hidden, length, sliding_spec, num_layers=2, mask=mask)
    assert len(caches_s) == 2 and all(len(layer) == 2 for layer in caches_s)
    sliding_ports = _as_port_map(builder_s.build({"logits": builder_s.inputs[0]}))
    assert sliding_ports.logical_inputs == ("hidden", "valid", "current", "attention_mask")
    assert sliding_ports.logical_outputs == ("logits",)
    assert sliding_ports.explicit_kv is True
    assert sliding_ports.rollback_alignment == 1


def test_export_mlir_prepares_kernels_before_building_graphs(tmp_path: Path, monkeypatch) -> None:
    from tiiny_export.exporters.common.craft import pipeline as craft_pipeline
    from tiiny_export.exporters.common.craft.pipeline import CraftExportPipeline, CraftGraphSpec
    from tiiny_export.exporters.common.craft.policy import CompilePolicy, KernelCandidate

    events: list[str] = []

    class _FakeOp:
        def compile(self, cache_dir: Path) -> Path:
            events.append(f"compile:{Path(cache_dir).name}")
            bundle = Path(cache_dir) / "k_bundle"
            bundle.mkdir(parents=True, exist_ok=True)
            return bundle

        def verify(self, path: Path) -> Path:
            return Path(path).resolve()

    class _MlirPipeline(CraftExportPipeline):
        def kernel_candidates(self) -> tuple[KernelCandidate, ...]:
            return (KernelCandidate("k1", "block", supported=True, op_factory=_FakeOp),)

        def build_graphs(self) -> tuple[CraftGraphSpec, ...]:
            binding = self.kernel_binding("k1")
            assert binding is not None and binding.backend == "tk" and binding.bundle_dir is not None
            events.append("build_graphs")
            return (
                CraftGraphSpec(
                    name="g0",
                    component="demo",
                    bucket="s1",
                    weight_group="main",
                    program=object(),
                    registry=object(),
                    compile_options=object(),
                ),
            )

    from contextlib import nullcontext
    from types import SimpleNamespace

    monkeypatch.setattr(CraftGraphSpec, "debug_plan", property(lambda self: SimpleNamespace(reuse=nullcontext)))
    monkeypatch.setattr(craft_pipeline, "emit_program_artifacts", lambda program, graph_dir, **kw: None)
    pipe = _MlirPipeline(model_dir=tmp_path, model_name="demo", compile_policy=CompilePolicy.optimized())
    doc = pipe.export_mlir(tmp_path / "out")
    assert events == ["compile:tiiny_kernels", "build_graphs"]
    assert [g["name"] for g in doc["graphs"]] == ["g0"]
