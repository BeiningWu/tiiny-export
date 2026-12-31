"""Deterministic Craft export, compilation, and bundle materialization pipeline.

Models keep their own graph construction, quantization policies, and special
weight resolvers, while inheriting one uniform lifecycle:

    declare graphs -> validate/merge bindings -> emit IR (on demand)
      -> compile graphs (serial or parallel) -> validate weight slots
      -> materialize shared weight packages & lookup assets -> CraftBundle
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from tiiny_export.core.diagnostics import current_run, phase
from tiiny_export.core.display import fmt_elapsed
from tiiny_export.core.io import write_json
from tiiny_export.exporters.common.component_spec import CraftBundle
from tiiny_export.exporters.common.craft.artifacts import add_sdk_package
from tiiny_export.exporters.common.craft.inspect import emit_program_artifacts
from tiiny_export.exporters.common.craft.scheduler import (
    compute_worker_jobs,
    graph_block_signatures,
    run_craft_tasks,
)
from tiiny_export.exporters.common.craft.worker import (
    _bundle_digests,
    _compile_graph_worker,  # noqa: F401
    _compile_report_summary,  # noqa: F401
    _fmt_bytes,
    _has_external_stages,  # noqa: F401
    _inspect_bundle_identity,
    _load_pipeline_class,  # noqa: F401
    _materialize_bundle_worker,  # noqa: F401
    _prepare_graph_spec,
    _resolve_debug_dir,
    _restore_compiled_graph,
    _transfer_compiled_graph,  # noqa: F401
    _worker_log,
    _worker_pipeline,  # noqa: F401
)


if TYPE_CHECKING:
    import tiiny_ir as tir

    from tiiny_craft.weights.registry import BindingRegistry
    from tiiny_export.exporters.common.craft.packed import PackedWeight
    from tiiny_export.exporters.common.craft.policy import (
        CompilePolicy,
        KernelCandidate,
        ResolvedKernelBinding,
        ResolvedKernelPolicy,
    )
    from tiiny_export.exporters.common.craft.weights import CraftWeightResolver
    from tiiny_kernels import Kernel
    from tiiny_kernels.ops import KernelOp


EmitIRMode = Literal["auto", "always", "never"]


def validate_safe_name(name: str, *, label: str = "model_name") -> str:
    """Validate a directory-safe artifact identifier."""
    if not name or Path(name).name != name or name in (".", "..") or "\\" in name:
        raise ValueError(f"{label} must be a directory-safe name, got {name!r}")
    return name


def slugify_token(value: str | int) -> str:
    """Normalize a bucket or artifact token into a clean lowercase identifier."""
    text = str(value).strip().lower()
    text = text.replace(":", "x")
    text = re.sub(r"[^a-z0-9_]+", "_", text).strip("_")
    if not text:
        raise ValueError(f"cannot normalize empty artifact token: {value!r}")
    return text


def format_graph_name(model_name: str, component: str, bucket_slug: str | None = None) -> str:
    """Build a canonical self-describing graph stem: <model>_<component>[_<bucket>]."""
    parts = [slugify_token(model_name), slugify_token(component)]
    if bucket_slug:
        parts.append(slugify_token(bucket_slug))
    return "_".join(parts)


def default_cpp_v2_build_options(*, flash_attention: int = 0, jobs: int = 8) -> tir.BuildOptions:
    """Return the standard XH2 cpp-v2 ``tir.BuildOptions`` shared by Craft video/model graphs."""
    import tiiny_ir as tir

    return tir.BuildOptions(
        ncore=2,
        opt_level=2,
        subgraph_level=0,
        intrinsic_mode=True,
        jobs=jobs,
        codegen_backend="cpp-v2",
        flash_attention=flash_attention,
    )


def with_named_ports(
    program: tir.Program,
    inputs: Sequence[str],
    outputs: Sequence[str],
    *,
    scratch: str = "sdk_scratch",
) -> tir.Program:
    """Attach explicit ``tir.PortNaming`` to a dataflow ``tir.Program``."""
    import tiiny_ir as tir

    return replace(
        program,
        dataflow=replace(
            program.dataflow,
            port_names=tir.PortNaming(inputs=tuple(inputs), outputs=tuple(outputs), scratch=scratch),
        ),
    )


@dataclass(frozen=True)
class CraftCacheLayout:
    """Canonical cache directory layout under <work-dir>/<model>/cache/craft/."""

    root: Path

    @classmethod
    def from_dir(cls, cache_dir: str | Path) -> CraftCacheLayout:
        return cls(Path(cache_dir).resolve())

    @property
    def sdk(self) -> Path:
        return self.root / "sdk"

    def compile_samples(self, weight_group: str) -> Path:
        return self.root / "compile_samples" / slugify_token(weight_group)

    def quantized_params(self, weight_group: str) -> Path:
        return self.root / "quantized_params" / slugify_token(weight_group)

    def baked_params(self, weight_group: str) -> Path:
        return self.root / "baked_params" / slugify_token(weight_group)

    @property
    def tiiny_kernels(self) -> Path:
        return self.root / "tiiny_kernels"


@dataclass(frozen=True)
class CraftGraphSpec:
    """One declarative graph bucket owned by a CraftExportPipeline."""

    component: str
    bucket: str | int
    name: str
    weight_group: str
    program: tir.Program
    registry: BindingRegistry
    compile_options: tir.BuildOptions
    block_names: Mapping[str, str] | None = None
    inputs: Mapping[str, tir.TensorSpec] | None = None
    outputs: Mapping[str, tir.TensorSpec] | None = None
    packed_weights: tuple[PackedWeight, ...] = ()

    @property
    def readonly(self) -> tuple:
        return getattr(getattr(self.program, "dataflow", None), "readonly", ())

    def audit_weights(self, resolver: CraftWeightResolver, compiled: tir.CompiledGraph) -> dict[str, int]:
        if not self.readonly and not self.packed_weights:
            return resolver.validate_compiled_weights(compiled, registry=self.registry)
        return resolver.validate_compiled_weights(
            compiled,
            registry=self.registry,
            readonly=self.readonly,
            packed_weights=self.packed_weights,
        )

    @cached_property
    def plan(self) -> tir.ExecutionPlan:
        import tiiny_ir as tir

        return tir.capture_program(self.program)

    @cached_property
    def debug_plan(self) -> tir.ExecutionPlan:
        import tiiny_ir as tir

        from tiiny_craft.ir.debug import readable_ir

        # Semantic debug locations must never enter compiler cache identities.
        with readable_ir():
            return tir.capture_program(self.program)


@dataclass
class DeferredCraftSubmission:
    """Captured CraftExportPipeline build ready for cross-group async compilation."""

    pipeline: CraftExportPipeline
    specs: tuple[CraftGraphSpec, ...]
    resolvers: dict[str, Any]
    cache_dir: Path
    ir_root: Path
    output_dir: Path
    emit_ir: EmitIRMode
    bundle_kwargs: dict[str, Any]


class _DeferredCraftBuild(BaseException):
    """Internal control-flow sentinel returning a deferred Craft build to run_craft_group."""

    def __init__(self, submission: DeferredCraftSubmission) -> None:
        super().__init__("deferred craft build")
        self.submission = submission


_defer_craft_capture: ContextVar[bool] = ContextVar("tiiny_export_defer_craft_capture", default=False)


@contextmanager
def defer_craft_bundle_capture():
    """Cause CraftExportPipeline.export_bundle to capture specs and defer compilation."""
    token = _defer_craft_capture.set(True)
    try:
        yield
    finally:
        _defer_craft_capture.reset(token)


@dataclass(frozen=True)
class GraphEntry:
    """Declarative lazy graph entry mapping one canonical graph name to its builder."""

    name: str
    build: Callable[[], CraftGraphSpec]


class CraftExportPipeline:
    """Template-method base class for deterministic Craft export and compilation.

    Subclasses own only model-specific declarations:
      - ``build_graphs()`` (required)
      - ``create_resolver(...)`` (optional; defaults to CraftWeightResolver)
      - ``cache_namespace(...)`` (optional; shares internal caches across weight groups)
      - ``materialize_assets(...)`` (optional; defaults to no extra assets)
      - ``post_compile_check(...)`` (optional)
      - ``worker_kwargs()`` (must return JSON-serializable kwargs to reconstruct
        this pipeline inside parallel compile workers)
    """

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str,
        use_tiiny_kernels: bool = False,
        compile_policy: CompilePolicy | None = None,
        kernel_cache_dir: str | Path | None = None,
        kernel_bundles: Mapping[str, str] | None = None,
    ) -> None:
        from tiiny_export.exporters.common.craft.policy import CompilePolicy as _CompilePolicy

        self.model_dir = Path(model_dir).resolve()
        self.model_name = validate_safe_name(model_name)
        self.compile_policy: CompilePolicy = (
            compile_policy if compile_policy is not None else _CompilePolicy.from_flag(bool(use_tiiny_kernels))
        )
        self.use_tiiny_kernels = self.compile_policy.mode == "optimized"
        if self.compile_policy.mode == "native" and kernel_bundles:
            from tiiny_export.exporters.common.craft.policy import PolicyConflictError

            raise PolicyConflictError("CompilePolicy.native() does not accept pre-injected kernel_bundles")
        self.kernel_cache_dir = str(Path(kernel_cache_dir).resolve()) if kernel_cache_dir is not None else None
        self._injected_bundles: dict[str, str] | None = (
            {str(k): str(v) for k, v in kernel_bundles.items()} if kernel_bundles is not None else None
        )
        self._resolved_kernels: dict[str, str] = {}
        self._kernels_prepared: bool = False
        self._kernel_digests: dict[str, str] | None = None
        self._kernel_bindings: dict[str, ResolvedKernelBinding] | None = None
        self._resolved_policy: ResolvedKernelPolicy | None = None
        self._cached_candidates: tuple[KernelCandidate, ...] | None = None

    def kernel_candidates(self) -> Sequence[KernelCandidate] | None:
        """Optional declarative list of tiiny-kernels candidates for joint policy routing."""
        return None

    def _candidates(self) -> tuple[KernelCandidate, ...] | None:
        if self._cached_candidates is not None:
            return self._cached_candidates
        candidates = self.kernel_candidates()
        if candidates is None:
            return None
        self._cached_candidates = tuple(candidates)
        return self._cached_candidates

    def _raw_worker_bundles(self) -> dict[str, str]:
        if self._kernels_prepared:
            return dict(self._resolved_kernels)
        if self._injected_bundles is not None:
            return dict(self._injected_bundles)
        return {}

    def resolved_kernel_policy(self) -> ResolvedKernelPolicy | None:
        """Evaluate ``kernel_candidates()`` under ``self.compile_policy`` and cache the result."""
        if self._resolved_policy is not None:
            return self._resolved_policy
        candidates = self._candidates()
        if candidates is None:
            return None
        from tiiny_export.exporters.common.craft.policy import PolicyConflictError, resolve_kernel_policy

        if self.compile_policy.mode == "optimized" and self._injected_bundles:
            disable_set = set(self.compile_policy.disable)
            by_key = {c.key: c for c in candidates}
            for key in self._injected_bundles:
                candidate = by_key.get(key)
                if candidate is None:
                    if key in disable_set:
                        raise PolicyConflictError(f"Pre-injected bundle {key!r} conflicts with CompilePolicy disable")
                    continue
                if candidate.key in disable_set or candidate.component in disable_set:
                    raise PolicyConflictError(
                        f"Pre-injected bundle {candidate.key!r} conflicts with CompilePolicy disable"
                    )
        resolved = resolve_kernel_policy(candidates, self.compile_policy)
        self._resolved_policy = resolved
        return resolved

    def declare_kernels(self) -> Mapping[str, KernelOp | Kernel]:
        """Map logical keys to specialized operators or source recipes for parent-process compilation."""
        policy = self.resolved_kernel_policy()
        if policy is not None:
            return dict(policy.selected_kernels)
        return {}

    def _build_kernel_bindings(
        self,
        policy: ResolvedKernelPolicy | None,
        resolved: Mapping[str, str],
        digests: Mapping[str, str],
    ) -> dict[str, ResolvedKernelBinding]:
        from tiiny_export.exporters.common.craft.policy import ResolvedKernelBinding

        bindings: dict[str, ResolvedKernelBinding] = {}
        if policy is not None:
            candidates = {c.key: c for c in self._candidates() or ()}
            for key, decision in policy.decisions.items():
                if decision.backend == "hmcc":
                    bindings[key] = ResolvedKernelBinding(
                        key=key,
                        component=decision.component,
                        backend="hmcc",
                        reason=decision.reason,
                    )
                    continue
                bundle_dir = resolved.get(key)
                if bundle_dir is None:
                    continue
                kernel_name, recipe_sha256, layouts = _inspect_bundle_identity(bundle_dir)
                candidate = candidates[key]
                packed_layouts = ()
                graph_flags = ()
                if candidate.graph_flags is not None:
                    op = policy.selected_kernels[key]
                    if not getattr(op, "weight_layouts", ()):
                        # Raw recipes carry fingerprints only. Use the declared packing
                        # contract and verify its fingerprints against the actual archive.
                        if candidate.op_factory is None:
                            raise ValueError(f"Missing packing contract for {key!r}")
                        op = candidate.op_factory()
                    packed_layouts = tuple(getattr(op, "weight_layouts", ()))
                    if not packed_layouts:
                        raise ValueError(f"Missing packed layouts for {key!r}")
                    graph_flags = tuple((field, getattr(op.problem, field)) for field in candidate.graph_flags)
                bindings[key] = ResolvedKernelBinding(
                    key=key,
                    component=decision.component,
                    backend="tk",
                    reason=decision.reason,
                    bundle_dir=str(Path(bundle_dir).resolve()),
                    bundle_digest=digests.get(key),
                    recipe_sha256=recipe_sha256,
                    kernel_name=kernel_name,
                    weight_layouts=layouts,
                    replaced=decision.replaced,
                    packed_layouts=packed_layouts,
                    graph_flags=graph_flags,
                )
        for key, bundle_dir in resolved.items():
            if key in bindings:
                continue
            kernel_name, recipe_sha256, layouts = _inspect_bundle_identity(bundle_dir)
            bindings[key] = ResolvedKernelBinding(
                key=key,
                component=key,
                backend="tk",
                reason="declared",
                bundle_dir=str(Path(bundle_dir).resolve()),
                bundle_digest=digests.get(key),
                recipe_sha256=recipe_sha256,
                kernel_name=kernel_name,
                weight_layouts=layouts,
            )
        return bindings

    def _apply_worker_bindings(
        self,
        bindings: Mapping[str, ResolvedKernelBinding],
        *,
        actual_digests: Mapping[str, str] | None = None,
    ) -> None:
        from tiiny_export.exporters.common.craft.policy import ResolvedKernelPolicy, RouteDecision

        raw_bundles = self._raw_worker_bundles()
        digests = actual_digests if actual_digests is not None else _bundle_digests(raw_bundles)
        for outer_key, binding in bindings.items():
            if binding.key != outer_key:
                raise ValueError(f"Kernel binding key mismatch: outer key {outer_key!r} != binding key {binding.key!r}")
        tk_keys = {key for key, binding in bindings.items() if binding.backend == "tk"}
        if tk_keys != set(raw_bundles):
            raise ValueError(f"Kernel binding set mismatch: bindings={sorted(tk_keys)}, bundles={sorted(raw_bundles)}")
        candidates = self._candidates()
        if candidates is not None:
            missing = sorted({c.key for c in candidates} - set(bindings))
            if missing:
                raise ValueError(f"Worker request is missing frozen kernel bindings: {', '.join(missing)}")
            for candidate in candidates:
                binding = bindings[candidate.key]
                if binding.backend == "tk" and candidate.graph_flags is not None:
                    if not binding.packed_layouts or set(dict(binding.graph_flags)) != set(candidate.graph_flags):
                        raise ValueError(f"Invalid packed kernel graph metadata for {candidate.key!r}")

        decisions: dict[str, RouteDecision] = {}
        for key, binding in bindings.items():
            if binding.backend == "hmcc":
                if key in raw_bundles:
                    raise ValueError(f"Kernel binding {key!r} is routed to hmcc but worker received a bundle")
            else:
                bundle_dir = raw_bundles[key]
                bundle_path = Path(bundle_dir).resolve()
                if binding.bundle_dir is None or Path(binding.bundle_dir).resolve() != bundle_path:
                    raise ValueError(
                        f"Kernel binding bundle_dir mismatch for {key!r}: "
                        f"binding={binding.bundle_dir!r}, bundle={bundle_dir!r}"
                    )
                if (bundle_path / "checksums.json").is_file():
                    if binding.bundle_digest is None or digests.get(key) != binding.bundle_digest:
                        raise ValueError(f"Kernel bundle digest mismatch after parent resolution: {key}")
                if (bundle_path / "model.json").is_file():
                    kernel_name, recipe_sha256, actual_layouts = _inspect_bundle_identity(bundle_path)
                    if recipe_sha256 is not None and binding.recipe_sha256 != recipe_sha256:
                        raise ValueError(f"Kernel implementation mismatch after parent resolution: {key}")
                    if kernel_name is not None and binding.kernel_name != kernel_name:
                        raise ValueError(f"Kernel name mismatch after parent resolution: {key}")
                    if actual_layouts != dict(binding.weight_layouts):
                        raise ValueError(f"Kernel weight layout mismatch after parent resolution: {key}")
            decisions[key] = RouteDecision(
                key=key,
                component=binding.component,
                backend=binding.backend,
                reason=binding.reason,
                replaced=binding.replaced,
            )
        self._resolved_kernels = dict(raw_bundles)
        self._injected_bundles = None
        self._kernel_bindings = dict(bindings)
        self._kernel_digests = dict(digests)
        self._kernels_prepared = True
        if decisions:
            self._resolved_policy = ResolvedKernelPolicy(
                mode=self.compile_policy.mode,
                decisions=decisions,
                selected_kernels={},
            )

    @staticmethod
    def _optional_bundle_digests(resolved: Mapping[str, str]) -> dict[str, str]:
        if not resolved:
            return {}
        from tiiny_kernels.xh2.bundle import bundle_digest

        digests: dict[str, str] = {}
        for key, path in resolved.items():
            checksum_path = Path(path).resolve() / "checksums.json"
            if checksum_path.is_file():
                digests[key] = bundle_digest(path)
        return digests

    def prepare_kernels(self, cache_dir: str | Path | None = None) -> dict[str, str]:
        """Resolve, verify, and freeze all declared KernelOps once (never inside worker processes)."""
        if self._kernels_prepared:
            return self._resolved_kernels
        from tiiny_export.exporters.common.craft.kernels import resolve_kernel_ops
        from tiiny_export.exporters.common.craft.policy import PolicyConflictError

        candidates = self._candidates()
        policy = self.resolved_kernel_policy() if candidates is not None else None

        if not self.use_tiiny_kernels:
            if self._injected_bundles:
                raise PolicyConflictError("CompilePolicy.native() does not accept pre-injected kernel_bundles")
            self._resolved_kernels = {}
            self._injected_bundles = None
            self._kernel_digests = {}
            self._kernels_prepared = True
            self._kernel_bindings = self._build_kernel_bindings(policy, {}, {})
            return self._resolved_kernels

        effective_cache = (
            self.kernel_cache_dir
            if self.kernel_cache_dir is not None
            else (str(Path(cache_dir).resolve()) if cache_dir is not None else None)
        )
        declared = dict(self.declare_kernels())
        injected = dict(self._injected_bundles or {})
        if policy is not None:
            for key in injected:
                if key not in declared:
                    raise PolicyConflictError(f"Pre-injected kernel bundle {key!r} is not selected by CompilePolicy")
        to_compile = {key: op for key, op in declared.items() if key not in injected}
        if to_compile and effective_cache is None:
            return {}

        resolved = (
            dict(resolve_kernel_ops(to_compile, cache_dir=effective_cache))
            if to_compile and effective_cache is not None
            else {}
        )
        for key, raw_path in injected.items():
            path = Path(raw_path).expanduser().resolve(strict=True)
            if key in declared:
                resolved[key] = str(Path(declared[key].verify(path)).resolve())
            else:
                from tiiny_kernels.xh2.bundle import load_bundle

                resolved[key] = str(load_bundle(path).directory)

        digests = self._optional_bundle_digests(resolved)
        self._resolved_kernels = resolved
        self._injected_bundles = None
        self._kernel_digests = digests if len(digests) == len(resolved) else None
        self._kernels_prepared = True
        self._kernel_bindings = self._build_kernel_bindings(policy, resolved, digests)
        return self._resolved_kernels

    def resolved_kernels(self) -> dict[str, str]:
        """Return resolved ``{logical_key: bundle_dir}`` mapping, preparing lazily if configured."""
        return self.prepare_kernels()

    def kernel_bundle(self, key: str) -> str | None:
        """Look up one resolved external kernel bundle directory by logical key."""
        return self.resolved_kernels().get(key)

    def kernel_bindings(self) -> dict[str, ResolvedKernelBinding] | None:
        """Return parent-frozen per-key bindings once kernels have been prepared or injected by a worker."""
        if not self._kernels_prepared and (not self.use_tiiny_kernels or self._injected_bundles is not None):
            self.prepare_kernels()
        return dict(self._kernel_bindings) if self._kernel_bindings is not None else None

    def kernel_binding(self, key: str) -> ResolvedKernelBinding | None:
        """Look up one parent-frozen ResolvedKernelBinding by logical key."""
        if not self._kernels_prepared and (not self.use_tiiny_kernels or self._injected_bundles is not None):
            self.prepare_kernels()
        if self._kernel_bindings is None:
            return None
        return self._kernel_bindings.get(key)

    def require_kernel_bundle(self, key: str) -> str | None:
        """Return the prepared bundle path for ``key``, or raise if policy selected it without preparation."""
        binding = self.kernel_binding(key)
        if binding is not None:
            return binding.bundle_dir if binding.backend == "tk" else None
        policy = self.resolved_kernel_policy()
        if policy is not None and policy.uses(key):
            raise ValueError(
                f"{type(self).__name__} kernel {key!r} requires a prepared kernel bundle; "
                "call prepare_kernels(cache_dir) or set kernel_cache_dir"
            )
        return self.kernel_bundle(key)

    def worker_request(self) -> dict[str, Any]:
        """Keep worker integrity checks separate from the model's constructor parameters."""
        if not self._kernels_prepared:
            self.prepare_kernels()
        if not self._kernels_prepared:
            pending = sorted(key for key in self.declare_kernels() if key not in (self._injected_bundles or {}))
            raise ValueError(
                f"Cannot build worker_request before prepare_kernels(cache_dir) compiles pending tiiny-kernels: "
                f"{', '.join(pending)}"
            )
        cls = type(self)
        request = {"pipeline_class": f"{cls.__module__}:{cls.__qualname__}", "pipeline_kwargs": self.worker_kwargs()}
        if self._resolved_kernels:
            if self._kernel_digests is None:
                digests = self._optional_bundle_digests(self._resolved_kernels)
                if len(digests) == len(self._resolved_kernels):
                    self._kernel_digests = digests
            if self._kernel_digests is not None:
                request["kernel_digests"] = dict(self._kernel_digests)
        if self._kernel_bindings is not None:
            request["kernel_bindings"] = {key: binding.to_dict() for key, binding in self._kernel_bindings.items()}
        return request

    def worker_kwargs(self) -> dict[str, Any]:
        """Return JSON-serializable __init__ kwargs for parallel worker reconstruction."""
        if not self._kernels_prepared and self._injected_bundles is not None:
            self.prepare_kernels()
        kwargs: dict[str, Any] = {"model_dir": str(self.model_dir), "model_name": self.model_name}
        if self.use_tiiny_kernels:
            kwargs["use_tiiny_kernels"] = True
        if self._kernels_prepared and (self.use_tiiny_kernels or self._resolved_kernels):
            kwargs["kernel_bundles"] = dict(self._resolved_kernels)
        return kwargs

    def graph_entries(self) -> Sequence[GraphEntry] | None:
        """Optional declarative graph catalog; when implemented, drives both build_graphs() and build_graph()."""
        return None

    def build_graphs(self) -> list[CraftGraphSpec]:
        """Declare every graph bucket without reading checkpoint tensor payloads."""
        entries = self.graph_entries()
        if entries is not None:
            return [entry.build() for entry in entries]
        raise NotImplementedError

    def build_graph(self, graph_name: str) -> CraftGraphSpec | None:
        """Build one named graph bucket; avoids constructing sibling buckets in workers."""
        entries = self.graph_entries()
        if entries is not None:
            for entry in entries:
                if entry.name == graph_name:
                    return entry.build()
            return None
        return next((item for item in self.build_graphs() if item.name == graph_name), None)

    def cache_namespace(self, weight_group: str) -> str:
        """Choose internal sample/parameter storage independently of deployment weight groups."""
        return weight_group

    def create_resolver(
        self,
        weight_group: str,
        registry: BindingRegistry,
        params_cache_dir: Path,
    ) -> CraftWeightResolver:
        from tiiny_export.exporters.common.craft.weights import CraftWeightResolver

        del weight_group
        return CraftWeightResolver(self.model_dir, registry, cache_dir=params_cache_dir)

    def materialize_assets(
        self,
        weight_group: str,
        resolver: CraftWeightResolver,
        bundle_root: Path,
    ) -> dict[str, dict[str, str]]:
        del weight_group, resolver, bundle_root
        return {}

    def transform_compiled_graph(
        self,
        spec: CraftGraphSpec,
        compiled: tir.CompiledGraph,
        graph_debug_dir: Path,
    ) -> tir.CompiledGraph:
        del spec, graph_debug_dir
        return compiled

    def post_compile_check(
        self,
        weight_group: str,
        specs: tuple[CraftGraphSpec, ...],
        compiled: tuple[tir.CompiledGraph, ...],
    ) -> None:
        del weight_group, specs, compiled

    # -- deterministic common path ------------------------------------------

    @staticmethod
    def _validate_specs(specs: Sequence[CraftGraphSpec]) -> tuple[CraftGraphSpec, ...]:
        items = tuple(specs)
        if not items:
            raise ValueError("CraftExportPipeline.build_graphs() returned no graphs")
        names = [spec.name for spec in items]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate Craft graph names: {names}")
        buckets = [(spec.component, spec.bucket) for spec in items]
        if len(set(buckets)) != len(buckets):
            raise ValueError(f"duplicate Craft (component, bucket) declarations: {buckets}")
        return items

    @staticmethod
    def _group_specs(specs: Sequence[CraftGraphSpec]) -> dict[str, tuple[CraftGraphSpec, ...]]:
        grouped: dict[str, list[CraftGraphSpec]] = {}
        for spec in specs:
            grouped.setdefault(spec.weight_group, []).append(spec)
        return {group: tuple(members) for group, members in grouped.items()}

    def export_mlir(self, output_dir: str | Path) -> dict[str, Any]:
        """Emit verified MLIR and readable views for every graph without reading weights."""
        root = Path(output_dir).resolve()
        ir_root = root / "ir"
        ir_root.mkdir(parents=True, exist_ok=True)
        if not self._kernels_prepared:
            with phase("export", "prepare_kernels"):
                self.prepare_kernels(CraftCacheLayout(root / "cache").tiiny_kernels)
        with phase("export", "build_graphs"):
            specs = self._validate_specs(self.build_graphs())
        records: list[dict[str, Any]] = []
        for spec in specs:
            graph_dir = ir_root / spec.name
            with phase("export", spec.name, artifact_directory=graph_dir), spec.debug_plan.reuse():
                emit_program_artifacts(spec.program, graph_dir, block_names=spec.block_names)
            record: dict[str, Any] = {
                "name": spec.name,
                "component": spec.component,
                "bucket": spec.bucket,
                "weight_group": spec.weight_group,
                "index": f"{spec.name}/index.json",
            }
            if spec.inputs is not None:
                record["inputs"] = {k: {"shape": list(v.shape), "dtype": v.dtype} for k, v in spec.inputs.items()}
            if spec.outputs is not None:
                record["outputs"] = {k: {"shape": list(v.shape), "dtype": v.dtype} for k, v in spec.outputs.items()}
            records.append(record)
        document = {
            "version": 1,
            "purpose": "debug_only",
            "model_name": self.model_name,
            "graphs": records,
        }
        write_json(ir_root / "index.json", document)
        return document

    def _prepare_specs_and_resolvers(
        self,
        *,
        cache: CraftCacheLayout,
    ) -> tuple[tuple[CraftGraphSpec, ...], dict[str, CraftWeightResolver]]:
        if not self._kernels_prepared:
            with phase("export", "prepare_kernels"):
                self.prepare_kernels(cache.tiiny_kernels)
        with phase("export", "build_graphs"):
            specs = self._validate_specs(self.build_graphs())
        groups = self._group_specs(specs)
        from tiiny_craft.weights.registry import BindingRegistry

        resolvers: dict[str, CraftWeightResolver] = {}
        for weight_group, members in groups.items():
            merged = BindingRegistry.merge(spec.registry for spec in members)
            resolvers[weight_group] = self.create_resolver(
                weight_group, merged, cache.quantized_params(self.cache_namespace(weight_group))
            )
            for spec in members:
                for declaration in spec.packed_weights:
                    resolvers[weight_group].register_packed(declaration)
        return specs, resolvers

    def compile(
        self,
        *,
        cache_dir: str | Path,
        debug_dir: str | Path | None = None,
        max_concurrent: int | None = None,
        emit_ir: EmitIRMode = "auto",
    ) -> tuple[tuple[CraftGraphSpec, ...], tuple[tir.CompiledGraph, ...], dict[str, CraftWeightResolver]]:
        """Validate bindings across all graphs, compile every bucket, and return resolvers per weight group."""
        from tiiny_export.exporters.common.craft.weights import CraftCompileSamples

        cache = CraftCacheLayout.from_dir(cache_dir)
        ir_root = _resolve_debug_dir(cache=cache, model_name=self.model_name, debug_dir=debug_dir)
        specs, resolvers = self._prepare_specs_and_resolvers(cache=cache)
        groups = self._group_specs(specs)

        run = current_run()
        limit = (run.max_concurrent if run is not None else 1) if max_concurrent is None else max_concurrent
        if type(limit) is not int or limit < 0:
            raise ValueError("max_concurrent must be a nonnegative integer (0 = unlimited)")

        if limit == 1 or len(specs) < 2:
            samples_by_group = {
                group: CraftCompileSamples(resolver, cache.compile_samples(self.cache_namespace(group)))
                for group, resolver in resolvers.items()
            }
            compiled_list: list[tir.CompiledGraph] = []
            for spec in specs:
                graph_dir = ir_root / spec.name
                with phase("compile", spec.name, artifact_directory=graph_dir):
                    compiled_list.append(
                        _prepare_graph_spec(
                            spec,
                            resolver=resolvers[spec.weight_group],
                            samples=samples_by_group[spec.weight_group],
                            sdk_cache_dir=cache.sdk,
                            graph_debug_dir=graph_dir,
                            emit_ir=emit_ir,
                            transform_compiled=self.transform_compiled_graph,
                        )
                    )
            compiled = tuple(compiled_list)
        else:
            request = self.worker_request()
            worker_budget = len(specs) if limit == 0 else min(limit, len(specs))
            block_sigs = {spec.name: graph_block_signatures(spec) for spec in specs}
            tasks = []
            for spec in specs:
                default_jobs = getattr(spec.compile_options, "jobs", 8)
                jobs_override = compute_worker_jobs(default_jobs, worker_budget)
                worker_kwargs: dict[str, Any] = {
                    **request,
                    "graph_name": spec.name,
                    "cache_dir": str(cache.root),
                    "debug_dir": str(ir_root),
                    "emit_ir": emit_ir,
                }
                if jobs_override != default_jobs:
                    worker_kwargs["jobs_override"] = jobs_override
                tasks.append(
                    {
                        "name": spec.name,
                        "artifact_directory": str(ir_root / spec.name),
                        "kwargs": worker_kwargs,
                    }
                )
            compiled = tuple(
                run_craft_tasks(
                    "tiiny_export.exporters.common.craft.worker:_compile_graph_worker",
                    tasks,
                    max_concurrent=limit,
                    block_sigs_by_name=block_sigs,
                )
            )
            compiled = tuple(_restore_compiled_graph(graph, spec) for graph, spec in zip(compiled, specs, strict=True))

        compiled_by_name = {spec.name: graph for spec, graph in zip(specs, compiled, strict=True)}
        for weight_group, members in groups.items():
            self.post_compile_check(
                weight_group,
                members,
                tuple(compiled_by_name[spec.name] for spec in members),
            )
        return specs, compiled, resolvers

    def materialize_bundle(
        self,
        *,
        specs: tuple[CraftGraphSpec, ...],
        compiled: tuple[tir.CompiledGraph, ...],
        resolvers: dict[str, CraftWeightResolver],
        output_dir: str | Path,
        jobs: int | None = None,
    ) -> CraftBundle:
        """Run post-compile checks and materialize shared weight packages into a fresh CraftBundle."""
        import tiiny_ir as tir

        total_t0 = time.monotonic()
        root = Path(output_dir).resolve()
        if root.exists():
            raise FileExistsError(root)
        groups = self._group_specs(specs)
        jobs_info = f", jobs={jobs}" if jobs is not None else ""
        _worker_log(
            "craft:pack",
            f"start {self.model_name} ({len(specs)} graph(s), {len(groups)} weight group(s){jobs_info})",
        )
        compiled_by_name = {spec.name: graph for spec, graph in zip(specs, compiled, strict=True)}
        for weight_group, members in groups.items():
            self.post_compile_check(
                weight_group,
                members,
                tuple(compiled_by_name[spec.name] for spec in members),
            )

        bundle = CraftBundle(str(root), {}, {})
        single_group = len(groups) == 1

        for weight_group, members in groups.items():
            package_dir = root if single_group else root / weight_group
            group_compiled = tuple(compiled_by_name[spec.name] for spec in members)
            resolver = resolvers[weight_group]
            # Materialization may reconstruct the graph in a different process.
            for spec, graph in zip(members, group_compiled, strict=True):
                if spec.packed_weights or spec.readonly:
                    spec.audit_weights(resolver, graph)
            reads_before = sum(resolver.reads.values()) if hasattr(resolver, "reads") else 0
            _worker_log("craft:pack", f"packing {weight_group} ({len(members)} graph(s)) ...")
            t0 = time.monotonic()
            batch_ctx = resolver.batch_fingerprints() if hasattr(resolver, "batch_fingerprints") else nullcontext()
            with phase("package", weight_group, artifact_directory=package_dir), batch_ctx:
                if jobs is not None and jobs > 1 and hasattr(resolver, "prefetch_quantized"):
                    req_keys = {
                        src.checkpoint_key
                        for graph in group_compiled
                        for req in getattr(graph, "weight_requirements", ())
                        for src in req.sources
                    }
                    t_pre = time.monotonic()
                    warmed = resolver.prefetch_quantized(req_keys, jobs=jobs)
                    if warmed:
                        _worker_log(
                            "craft:pack",
                            f"prepared {warmed} quantized weight(s) for {weight_group} "
                            f"in {fmt_elapsed(time.monotonic() - t_pre)}",
                        )
                package = tir.export_package(
                    group_compiled, resolver, package_dir, **({"jobs": jobs} if jobs is not None else {})
                )
            pack_elapsed = time.monotonic() - t0
            reads_delta = (sum(resolver.reads.values()) - reads_before) if hasattr(resolver, "reads") else 0
            bin_size = package.weights.stat().st_size if package.weights.is_file() else 0
            _worker_log(
                "craft:pack",
                f"packed {weight_group}: {len(members)} hmm(s), weights.bin {_fmt_bytes(bin_size)}, "
                f"{reads_delta} checkpoint read(s) in {fmt_elapsed(pack_elapsed)}",
            )
            component_graphs: dict[str, dict[Any, str]] = {}
            for spec, graph in zip(members, group_compiled, strict=True):
                component_graphs.setdefault(spec.component, {})[spec.bucket] = graph.name
            add_sdk_package(bundle, package, weight_group, component_graphs)
            t_assets = time.monotonic()
            extra_assets = self.materialize_assets(weight_group, resolver, root)
            asset_count = sum(len(v) for v in extra_assets.values())
            if asset_count:
                _worker_log(
                    "craft:pack",
                    f"materialized {asset_count} runtime asset(s) for {weight_group} "
                    f"in {fmt_elapsed(time.monotonic() - t_assets)}",
                )
            for component_name, assets in extra_assets.items():
                if component_name not in bundle.components:
                    raise KeyError(f"materialize_assets referenced unknown component {component_name!r}")
                bundle.components[component_name].assets.update(assets)

        _worker_log("craft:pack", f"done {self.model_name} (total {fmt_elapsed(time.monotonic() - total_t0)})")
        return bundle

    def export_bundle(
        self,
        *,
        output_dir: str | Path,
        cache_dir: str | Path,
        debug_dir: str | Path | None = None,
        max_concurrent: int | None = None,
        emit_ir: EmitIRMode = "auto",
    ) -> CraftBundle:
        """Compile all buckets and materialize shared weight packages into a fresh CraftBundle."""
        root = Path(output_dir).resolve()
        if root.exists():
            raise FileExistsError(root)
        bundle_kwargs: dict[str, Any] = {}
        if _defer_craft_capture.get():
            cache = CraftCacheLayout.from_dir(cache_dir)
            ir_root = _resolve_debug_dir(cache=cache, model_name=self.model_name, debug_dir=debug_dir)
            specs, resolvers = self._prepare_specs_and_resolvers(cache=cache)
            raise _DeferredCraftBuild(
                DeferredCraftSubmission(
                    pipeline=self,
                    specs=specs,
                    resolvers=resolvers,
                    cache_dir=cache.root,
                    ir_root=ir_root,
                    output_dir=root,
                    emit_ir=emit_ir,
                    bundle_kwargs=bundle_kwargs,
                )
            )
        specs, compiled, resolvers = self.compile(
            cache_dir=cache_dir,
            debug_dir=debug_dir,
            max_concurrent=max_concurrent,
            emit_ir=emit_ir,
        )
        return self.materialize_bundle(
            specs=specs,
            compiled=compiled,
            resolvers=resolvers,
            output_dir=root,
            **bundle_kwargs,
        )


from tiiny_export.exporters.common.craft.text import (  # noqa: E402, F401
    TextCraftPipeline,
    run_pipeline_debug_cli,
)
