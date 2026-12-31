"""Fresh-interpreter Craft compilation and materialization worker helpers."""

from __future__ import annotations

import importlib
import json
import os
import pickle
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tiiny_export.core.diagnostics import current_run
from tiiny_export.core.display import fmt_elapsed
from tiiny_export.exporters.common.component_spec import CraftBundle
from tiiny_export.exporters.common.craft.inspect import emit_program_artifacts, record_compilation


if TYPE_CHECKING:
    import tiiny_ir as tir

    from tiiny_export.exporters.common.craft.pipeline import (
        CraftCacheLayout,
        CraftExportPipeline,
        CraftGraphSpec,
        EmitIRMode,
    )
    from tiiny_export.exporters.common.craft.weights import CraftCompileSamples, CraftWeightResolver


def _resolve_debug_dir(*, cache: CraftCacheLayout, model_name: str, debug_dir: str | Path | None) -> Path:
    from tiiny_export.exporters.common.craft.pipeline import slugify_token

    if debug_dir is not None:
        return Path(debug_dir).resolve()
    run = current_run()
    if run is not None:
        return (run.component_directory or run.directory / "components" / slugify_token(model_name)) / "ir"
    return cache.root / "debug" / slugify_token(model_name) / "ir"


def _worker_log(tag: str, message: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] [{tag}] {message}", flush=True)


def _fmt_bytes(num_bytes: int) -> str:
    value = float(max(0, num_bytes))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0 or unit == "TB":
            return f"{int(value)} {unit}" if unit == "B" else f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{num_bytes} B"


def _compile_report_summary(compiled: Any) -> str | None:
    report = getattr(compiled, "report", None)
    blocks = getattr(report, "blocks", ()) if report is not None else ()
    parts: list[str] = []
    if blocks:
        hits = sum(1 for block in blocks if getattr(block, "cache_hit", False))
        parts.append(f"blocks {hits}/{len(blocks)} cached")
    schedule_hit = getattr(compiled, "schedule_hit", None)
    if isinstance(schedule_hit, bool):
        parts.append("schedule hit" if schedule_hit else "schedule miss")
    return ", ".join(parts) if parts else None


def _has_external_stages(program: Any) -> bool:
    import tiiny_ir as tir

    external_type = getattr(tir, "ExternalStage", None)
    if external_type is None:
        return False
    return any(isinstance(stage, external_type) for stage in getattr(program, "following", ()))


def _prepare_graph_spec(
    spec: CraftGraphSpec,
    *,
    resolver: CraftWeightResolver,
    samples: CraftCompileSamples,
    sdk_cache_dir: Path,
    graph_debug_dir: Path,
    emit_ir: EmitIRMode = "auto",
    transform_compiled=None,
) -> tir.CompiledGraph:
    """Compile one graph with on-demand readable IR emission and weight-slot audit."""
    import tiiny_ir as tir

    if emit_ir not in ("auto", "always", "never"):
        raise ValueError(f"unsupported emit_ir mode: {emit_ir!r}")
    total_t0 = time.monotonic()
    opts = spec.compile_options
    opt_bits = [
        f"component={spec.component}",
        f"bucket={spec.bucket}",
    ]
    if hasattr(opts, "opt_level"):
        opt_bits.append(f"O{opts.opt_level}")
    if hasattr(opts, "ncore"):
        opt_bits.append(f"ncore={opts.ncore}")
    if hasattr(opts, "jobs"):
        opt_bits.append(f"jobs={opts.jobs}")
    _worker_log("craft:compile", f"start {spec.name} ({', '.join(opt_bits)})")

    graph_debug_dir.mkdir(parents=True, exist_ok=True)
    index_path = graph_debug_dir / "index.json"
    document: dict[str, Any] | None = None
    has_external = _has_external_stages(spec.program)

    if has_external:
        prepare_target: Any = spec.program
        _worker_log("craft:compile", f"external stages detected; skipping plan capture/debug IR for {spec.name}")
    else:
        t0 = time.monotonic()
        plan = spec.plan
        prepare_target = plan
        block_count = len(getattr(getattr(plan, "lowered", None), "blocks", ()) or ())
        _worker_log(
            "craft:compile",
            f"captured plan ({block_count} block(s)) in {fmt_elapsed(time.monotonic() - t0)}",
        )
        if emit_ir == "always" or (emit_ir == "auto" and not index_path.is_file()):
            t0 = time.monotonic()
            with spec.debug_plan.reuse():
                document = emit_program_artifacts(spec.program, graph_debug_dir, block_names=spec.block_names)
            _worker_log("craft:compile", f"emitted debug IR in {fmt_elapsed(time.monotonic() - t0)}")

    _worker_log("craft:compile", f"preparing {spec.name} ...")
    t0 = time.monotonic()
    compiled = tir.prepare(
        prepare_target,
        options=spec.compile_options,
        cache_dir=sdk_cache_dir,
        name=spec.name,
        compile_weights=samples,
        diagnostics_dir=graph_debug_dir / "compiled",
    )
    prep_elapsed = time.monotonic() - t0
    summary = _compile_report_summary(compiled)
    summary_suffix = f" ({summary})" if summary else ""
    _worker_log("craft:compile", f"prepared {spec.name} in {fmt_elapsed(prep_elapsed)}{summary_suffix}")
    if resolver.reads:
        raise RuntimeError(f"{spec.name}: compilation must not read checkpoint payloads")

    t0 = time.monotonic()
    audit = spec.audit_weights(resolver, compiled)
    if transform_compiled is not None:
        compiled = transform_compiled(spec, compiled, graph_debug_dir)
    if has_external:
        if emit_ir != "never":
            document = {"version": 1, "purpose": "debug_only", "external_stages": True}
    elif emit_ir == "auto" and document is None:
        had_miss = compiled.report is not None and (
            not compiled.schedule_hit or any(not block.cache_hit for block in compiled.report.blocks)
        )
        if had_miss:
            with spec.debug_plan.reuse():
                document = emit_program_artifacts(spec.program, graph_debug_dir, block_names=spec.block_names)

    if document is not None:
        document["build_options"] = asdict(spec.compile_options)
        document["weight_binding_audit"] = audit
        record_compilation(graph_debug_dir, document, compiled)
    slot_count = audit.get("slot_count") if isinstance(audit, Mapping) else None
    slot_info = f" ({slot_count} weight slots)" if slot_count is not None else ""
    _worker_log("craft:compile", f"validated bindings{slot_info} in {fmt_elapsed(time.monotonic() - t0)}")
    _worker_log("craft:compile", f"done {spec.name} (total {fmt_elapsed(time.monotonic() - total_t0)})")
    return compiled


def _load_pipeline_class(qualname: str) -> type[CraftExportPipeline]:
    from tiiny_export.exporters.common.craft.pipeline import CraftExportPipeline

    module_name, class_name = qualname.split(":", 1)
    cls = getattr(importlib.import_module(module_name), class_name)
    if not isinstance(cls, type) or not issubclass(cls, CraftExportPipeline):
        raise TypeError(f"{qualname} is not a CraftExportPipeline subclass")
    return cls


def _bundle_digests(bundles: Mapping[str, str]) -> dict[str, str]:
    if not bundles:
        return {}
    from tiiny_kernels.xh2.bundle import bundle_digest

    return {key: bundle_digest(path) for key, path in bundles.items()}


def _inspect_bundle_identity(bundle_dir: str | Path) -> tuple[str | None, str | None, dict[str, str]]:
    """Read optional tiiny-kernels identity and weight layout fingerprints without failing on test stubs."""
    root = Path(bundle_dir).resolve()
    model_path = root / "model.json"
    if not model_path.is_file():
        return None, None, {}
    from tiiny_kernels.xh2.bundle import inspect_bundle

    info = inspect_bundle(root)
    doc = json.loads(model_path.read_bytes())
    raw_layouts = doc.get("tiiny_weight_layouts") or {}
    layouts = {str(k): str(v) for k, v in raw_layouts.items()} if isinstance(raw_layouts, Mapping) else {}
    return info.name, info.recipe_sha256, layouts


def _worker_pipeline(
    pipeline_class: str,
    pipeline_kwargs: dict[str, Any],
    kernel_digests: dict[str, str] | None = None,
    kernel_bindings: dict[str, Any] | None = None,
) -> CraftExportPipeline:
    """Check the parent's logical key to archive mapping and frozen bindings before rebuilding any graphs."""
    pipeline = _load_pipeline_class(pipeline_class)(**pipeline_kwargs)
    raw_bundles = pipeline._raw_worker_bundles()
    actual_digests: dict[str, str] | None = None
    if kernel_digests is not None:
        actual_digests = _bundle_digests(raw_bundles)
        keys = actual_digests.keys() | kernel_digests.keys()
        changed = sorted(key for key in keys if actual_digests.get(key) != kernel_digests.get(key))
        if changed:
            raise ValueError(f"Kernel bundles changed after parent resolution: {', '.join(changed)}")
    if kernel_bindings is not None:
        from tiiny_export.exporters.common.craft.policy import ResolvedKernelBinding

        parsed = {str(k): ResolvedKernelBinding.from_dict(v) for k, v in kernel_bindings.items()}
        pipeline._apply_worker_bindings(parsed, actual_digests=actual_digests)
    return pipeline


@dataclass(frozen=True)
class _CompiledGraphTransfer:
    compiled: Any
    binding_names: tuple[str, ...]
    binding_rows: tuple[tuple[Any, ...], ...]


def _transfer_compiled_graph(compiled: Any) -> Any:
    """Keep logical bindings while omitting dynamically generated slot classes from pickle."""
    bindings = getattr(compiled, "_bindings", None)
    if bindings is None:
        return compiled
    return _CompiledGraphTransfer(replace(compiled, _bindings=None), bindings.names, bindings.rows)


def _restore_compiled_graph(compiled: Any, spec: CraftGraphSpec) -> Any:
    if not isinstance(compiled, _CompiledGraphTransfer):
        return compiled
    bindings = replace(spec.program.constants, names=compiled.binding_names, rows=compiled.binding_rows)
    return replace(compiled.compiled, _bindings=bindings)


def _materialize_bundle_worker(
    *,
    pipeline_class: str,
    pipeline_kwargs: dict[str, Any],
    cache_dir: str,
    compiled_path: str,
    output_dir: str,
    bundle_kwargs: dict[str, Any],
    jobs: int,
    kernel_digests: dict[str, str] | None = None,
    kernel_bindings: dict[str, Any] | None = None,
) -> CraftBundle:
    from tiiny_export.exporters.common.craft.pipeline import CraftCacheLayout

    if type(jobs) is not int or jobs < 1:
        raise ValueError("materialization jobs must be a positive integer")
    # Parallelism inside materialize_bundle runs across independent weights in a
    # ThreadPoolExecutor; pin inner BLAS/OpenMP/Torch threads to 1 to prevent
    # N*N thread oversubscription and keep CPU baking bit-deterministic.
    inner_threads = 1 if jobs > 1 else jobs
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(inner_threads)
    pipeline = _worker_pipeline(pipeline_class, pipeline_kwargs, kernel_digests, kernel_bindings)
    cache = CraftCacheLayout.from_dir(cache_dir)
    specs, resolvers = pipeline._prepare_specs_and_resolvers(cache=cache)
    import torch

    torch.set_num_threads(inner_threads)
    with Path(compiled_path).open("rb") as stream:
        transferred = pickle.load(stream)
    compiled = tuple(_restore_compiled_graph(graph, spec) for graph, spec in zip(transferred, specs, strict=True))
    return pipeline.materialize_bundle(
        specs=specs, compiled=compiled, resolvers=resolvers, output_dir=output_dir, jobs=jobs, **bundle_kwargs
    )


def _compile_graph_worker(
    *,
    pipeline_class: str,
    pipeline_kwargs: dict[str, Any],
    graph_name: str,
    cache_dir: str,
    debug_dir: str,
    emit_ir: EmitIRMode,
    jobs_override: int | None = None,
    kernel_digests: dict[str, str] | None = None,
    kernel_bindings: dict[str, Any] | None = None,
) -> Any:
    """Generic fresh-interpreter worker for compiling one named CraftGraphSpec."""
    from tiiny_export.exporters.common.craft.pipeline import CraftCacheLayout
    from tiiny_export.exporters.common.craft.weights import CraftCompileSamples

    pipeline = _worker_pipeline(pipeline_class, pipeline_kwargs, kernel_digests, kernel_bindings)
    cache = CraftCacheLayout.from_dir(cache_dir)
    spec = pipeline.build_graph(graph_name)
    if spec is None:
        raise KeyError(f"worker could not find declared graph {graph_name!r}")
    if jobs_override is not None and hasattr(spec.compile_options, "jobs"):
        spec = replace(spec, compile_options=replace(spec.compile_options, jobs=jobs_override))
    namespace = pipeline.cache_namespace(spec.weight_group)
    resolver = pipeline.create_resolver(spec.weight_group, spec.registry, cache.quantized_params(namespace))
    for declaration in spec.packed_weights:
        resolver.register_packed(declaration)
    samples = CraftCompileSamples(resolver, cache.compile_samples(namespace))
    compiled = _prepare_graph_spec(
        spec,
        resolver=resolver,
        samples=samples,
        sdk_cache_dir=cache.sdk,
        graph_debug_dir=Path(debug_dir) / spec.name,
        emit_ir=emit_ir,
        transform_compiled=pipeline.transform_compiled_graph,
    )
    return _transfer_compiled_graph(compiled)
