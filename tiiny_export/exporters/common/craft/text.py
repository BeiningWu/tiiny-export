"""Text/VLM LLM Craft pipeline specialization and shared debug CLI."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from tiiny_export.core.diagnostics import run_context
from tiiny_export.core.io import write_json
from tiiny_export.exporters.common.craft.artifacts import LookupAsset, materialize_lookup_assets
from tiiny_export.exporters.common.craft.pipeline import (
    CraftExportPipeline,
    CraftGraphSpec,
    format_graph_name,
)


if TYPE_CHECKING:
    import tiiny_ir as tir

    from tiiny_export.exporters.common.craft.policy import CompilePolicy
    from tiiny_export.exporters.common.craft.weights import CraftWeightResolver
    from tiiny_kernels.spec import KernelSpecV2
    from tiiny_kernels.xh2.weights import WeightLayout


@dataclass(frozen=True)
class _PackedKernelView:
    """Graph-only view of a verified archive, independent of its implementation factory."""

    _spec: KernelSpecV2
    weight_layouts: tuple[tuple[str, WeightLayout], ...]
    problem: SimpleNamespace

    def spec(self) -> KernelSpecV2:
        return self._spec


class TextCraftPipeline(CraftExportPipeline):
    """Thin specialization for single-component Text/VLM LLM Craft exporters."""

    component_name: str = "llm"

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str,
        context_length: int,
        input_sequence_lengths: Sequence[int] = (256, 1),
        int8: bool = False,
        quant_groups: dict[str, Any] | None = None,
        cache_hmfp: bool = True,
        expected_num_layers: int | None = None,
        use_tiiny_kernels: bool = False,
        compile_policy: CompilePolicy | None = None,
        kernel_cache_dir: str | Path | None = None,
        kernel_bundles: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(
            model_dir=model_dir,
            model_name=model_name,
            use_tiiny_kernels=use_tiiny_kernels,
            compile_policy=compile_policy,
            kernel_cache_dir=kernel_cache_dir,
            kernel_bundles=kernel_bundles,
        )
        lengths = tuple(int(length) for length in input_sequence_lengths)
        if not lengths or len(set(lengths)) != len(lengths):
            raise ValueError("require nonempty distinct sequence-length buckets")
        self.context_length = int(context_length)
        self.input_sequence_lengths = lengths
        self.int8 = bool(int8)
        self.quant_groups = quant_groups
        self.cache_hmfp = bool(cache_hmfp)
        self.expected_num_layers = expected_num_layers

    @staticmethod
    def _check_routed_moe(rows: int, **options: Any) -> str | None:
        """Check both expert projections and per-bucket resources before selecting a fused router."""
        from tiiny_kernels.ops.moe.generic import GenericMoEOp, MoEProblem

        try:
            problem = MoEProblem(rows=rows, **options)
        except ValueError as exc:
            return str(exc)
        if not GenericMoEOp.supports(problem):
            return "unsupported routed MoE dimensions or SM layout"
        return None

    def worker_kwargs(self) -> dict[str, Any]:
        return {
            **super().worker_kwargs(),
            **({"use_tiiny_kernels": True} if self.use_tiiny_kernels else {}),
            "context_length": self.context_length,
            "input_sequence_lengths": list(self.input_sequence_lengths),
            "int8": self.int8,
            "quant_groups": self.quant_groups,
            "cache_hmfp": self.cache_hmfp,
            "expected_num_layers": self.expected_num_layers,
        }

    def graph_name(self, sequence_length: int) -> str:
        return format_graph_name(
            self.model_name,
            self.component_name,
            f"ctx{self.context_length}_s{sequence_length}",
        )

    def bind_packed_kernel(self, key: str) -> tuple[tir.ExternalStageV2, _PackedKernelView] | None:
        """Use the parent's selected layout and the archive's actual workspace in either process."""
        binding = self.kernel_binding(key)
        if binding is None or binding.backend != "tk":
            return None
        from tiiny_export.exporters.common.craft.kernels import bind_resolved_kernel
        from tiiny_kernels.spec import KernelSpecV2

        if not binding.packed_layouts:
            raise ValueError(f"Missing packed layouts for {key!r}")
        policy = self.resolved_kernel_policy()
        op = policy.selected_kernels.get(key) if policy is not None else None
        expected = getattr(op, "spec", None)
        spec, stage = bind_resolved_kernel(binding, expected_spec=expected() if callable(expected) else expected)
        if not isinstance(spec, KernelSpecV2):
            raise ValueError(f"Packed kernel {key!r} requires a V2 archive")
        # JSON object keys may be sorted in transit. Keep packed declarations in ABI order.
        layouts = dict(binding.packed_layouts)
        ordered = tuple((name, layouts[name]) for name, _ in spec.weights if name in layouts)
        return stage, _PackedKernelView(spec, ordered, SimpleNamespace(**dict(binding.graph_flags)))

    def build_graph_for_length(self, sequence_length: int) -> CraftGraphSpec | None:
        """Optional single-bucket hook; implement this to skip sibling buckets in parallel workers."""
        del sequence_length
        return None

    def build_graphs(self) -> list[CraftGraphSpec]:
        specs: list[CraftGraphSpec] = []
        for length in self.input_sequence_lengths:
            spec = self.build_graph_for_length(length)
            if spec is None:
                raise NotImplementedError("implement build_graph_for_length() or build_graphs()")
            specs.append(spec)
        return specs

    def build_graph(self, graph_name: str) -> CraftGraphSpec | None:
        for length in self.input_sequence_lengths:
            if self.graph_name(length) == graph_name:
                spec = self.build_graph_for_length(length)
                if spec is not None:
                    return spec
                break
        return super().build_graph(graph_name)

    def lookup_assets(self) -> dict[str, LookupAsset]:
        """Return runtime row-lookup safetensors assets (e.g. token_embedding.safetensors)."""
        return {}

    def materialize_assets(
        self,
        weight_group: str,
        resolver: CraftWeightResolver,
        bundle_root: Path,
    ) -> dict[str, dict[str, str]]:
        del weight_group
        lookups = self.lookup_assets()
        if not lookups:
            return {}
        written = materialize_lookup_assets(resolver, lookups, bundle_root)
        return {self.component_name: written}


def run_pipeline_debug_cli(
    pipeline_factory,
    *,
    argv: list[str] | None = None,
    sequence_lengths: tuple[int, ...] = (256, 1),
    context_length: int | None = 65536,
    supports_cache_hmfp: bool = True,
):
    """Standardized debug CLI (mlir / compile) for CraftExportPipeline subclasses."""
    import argparse

    from tiiny_export.core.quantization import parse_quant_groups

    parser = argparse.ArgumentParser(
        description="Inspect or compile native Craft graphs; use tiiny-export --backend craft for runtime packages"
    )
    parser.add_argument("action", choices=("mlir", "compile"))
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-name")
    parser.add_argument("--cache-dir")
    parser.add_argument("--input-sequence-lengths", type=int, nargs="+", default=sequence_lengths)
    if context_length is not None:
        parser.add_argument("--context-length", type=int, default=context_length)
    parser.add_argument("--int8", action="store_true")
    parser.add_argument("--quant-groups", type=parse_quant_groups)
    if supports_cache_hmfp:
        parser.add_argument("--cache-hmfp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--emit-ir", choices=("auto", "always", "never"), default="auto")
    parser.add_argument("--max-concurrent", type=int, default=1)
    args = vars(parser.parse_args(argv))
    action = args.pop("action")
    limit = args.pop("max_concurrent")
    emit_ir = args.pop("emit_ir")
    output_dir = Path(args.pop("output_dir"))
    cache_dir = args.pop("cache_dir") or str(output_dir / "cache")
    if limit < 0:
        parser.error("--max-concurrent must be nonnegative")
    args["model_name"] = args["model_name"] or Path(args["model_dir"]).resolve().name
    args["input_sequence_lengths"] = tuple(args["input_sequence_lengths"])
    if len(set(args["input_sequence_lengths"])) != len(args["input_sequence_lengths"]):
        parser.error("duplicate sequence-length buckets")

    pipeline = pipeline_factory(**args)
    with run_context(output_dir, {"action": action, "cache_dir": cache_dir, **args}, max_concurrent=limit):
        if action == "mlir":
            return pipeline.export_mlir(output_dir)
        _, compiled, _ = pipeline.compile(
            cache_dir=cache_dir,
            debug_dir=output_dir / "ir",
            max_concurrent=limit,
            emit_ir=emit_ir,
        )
        summary = {"graphs": [{"name": graph.name, "report": graph.report} for graph in compiled]}
        write_json(output_dir / "compile.json", summary)
        return compiled
