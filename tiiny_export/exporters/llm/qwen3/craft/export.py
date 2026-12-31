"""Qwen3 native Craft pipeline: model-specific declarations on TextCraftPipeline."""

from __future__ import annotations

from functools import cached_property
from pathlib import Path
from typing import Any

import tiiny_ir as tir

from tiiny_export.exporters.common.craft import (
    CraftGraphSpec,
    KernelCandidate,
    LookupAsset,
    TextCraftPipeline,
    bind_resolved_kernel,
    default_llm_build_options,
    run_pipeline_debug_cli,
    token_embedding_asset,
)

from .graph import Qwen3Graph, Qwen3Precision
from .model import Qwen3CraftConfig


class Qwen3CraftPipeline(TextCraftPipeline):
    """Declare Qwen3 prefill/decode graphs, compile options, and embedding lookup."""

    def kernel_candidates(self) -> tuple[KernelCandidate, ...]:
        """Declare head_norm, fused_mlp, and fused_attn as swappable tiiny-kernels candidates."""
        from .kernel_graph import final_norm_op

        candidates = [
            KernelCandidate(
                key="head_norm",
                component="head_norm",
                supported=True,
                op_factory=lambda: final_norm_op(self.config),
            ),
        ]
        cfg = self.config
        mlp_geom_ok = (
            self.precision.ffn_weights in (4, 5, 6, 7, 8)
            and 1024 < cfg.hidden_size <= 4096
            and cfg.hidden_size % 256 == 0
            and cfg.hidden_size % 1024 != 256
            and cfg.intermediate_size >= 512
            and (
                cfg.intermediate_size % 256 == 0
                or (cfg.intermediate_size >= 1088 and cfg.intermediate_size % 256 == 64)
            )
            and cfg.hidden_act == "silu"
        )
        attn_buckets = (
            cfg.head_dim == 128
            and self.precision.attention_qkvp == 8
            and all(s in (1, 256) for s in self.input_sequence_lengths)
        )

        def _attention_problem(rows: int):
            from tiiny_kernels.ops.attention.fused_w4 import FusedW4AttnProblem

            return FusedW4AttnProblem(
                rows=rows,
                context_length=self.context_length,
                hidden_size=cfg.hidden_size,
                num_heads=cfg.num_attention_heads,
                num_kv_heads=cfg.num_key_value_heads,
                head_dim=cfg.head_dim,
                rms_norm_eps=cfg.rms_norm_eps,
                cache_hmfp=self.precision.cache_hmfp,
                weight_bits=self.precision.attention_weights,
            )

        def _check_attention(rows: int) -> str | None:
            from tiiny_kernels.ops.attention.fused_w4 import FusedW4AttentionOp

            try:
                problem = _attention_problem(rows)
            except ValueError as exc:
                return str(exc)
            if not FusedW4AttentionOp.supports(problem):
                return "unsupported attention schedule or SM layout"
            return None

        seq_set = set(self.input_sequence_lengths)
        if any(s > 1 for s in seq_set) and 1 not in seq_set:
            mlp_seqs = (*self.input_sequence_lengths, 1)
        else:
            mlp_seqs = self.input_sequence_lengths
        for seq in mlp_seqs:
            # tiiny-2 verified: GenericW4MlpOp v4 wins at both decode (s=1) and prefill (s=256).
            if seq in (1, 256) and mlp_geom_ok:

                def _make_mlp(s=seq):
                    from tiiny_kernels.ops.ffn.w4 import GenericW4MlpOp, W4MlpProblem

                    return GenericW4MlpOp(
                        W4MlpProblem(
                            rows=s,
                            hidden_size=cfg.hidden_size,
                            intermediate_size=cfg.intermediate_size,
                            activation="silu",
                            fuse_norm=True,
                            rms_norm_eps=cfg.rms_norm_eps,
                            add_residual=True,
                            weight_bits=self.precision.ffn_weights,
                        )
                    )

                candidates.append(
                    KernelCandidate(
                        key=f"fused_mlp_s{seq}",
                        component=f"layer_mlp.{seq}",
                        supported=True,
                        op_factory=_make_mlp,
                        graph_flags=(),
                    )
                )
        if attn_buckets:
            for seq in self.input_sequence_lengths:

                def _make_attn(s=seq):
                    from tiiny_kernels.ops.attention.fused_w4 import FusedW4AttentionOp

                    return FusedW4AttentionOp(_attention_problem(s))

                candidates.append(
                    KernelCandidate(
                        key=f"fused_attn_s{seq}",
                        component=f"layer_attend.{seq}",
                        supported=True,
                        op_factory=_make_attn,
                        support_check=lambda s=seq: _check_attention(s),
                        layout_group="attention_cache",
                        graph_flags=(),
                    )
                )
        return tuple(candidates)

    @cached_property
    def config(self) -> Qwen3CraftConfig:
        cfg = Qwen3CraftConfig.from_model_dir(self.model_dir)
        cfg.validate(context_length=self.context_length, sequence_lengths=self.input_sequence_lengths)
        if self.expected_num_layers is not None and cfg.num_hidden_layers != self.expected_num_layers:
            raise ValueError(f"checkpoint has {cfg.num_hidden_layers} layers, expected {self.expected_num_layers}")
        return cfg

    @cached_property
    def precision(self) -> Qwen3Precision:
        return Qwen3Precision.from_quant(int8=self.int8, quant_groups=self.quant_groups, cache_hmfp=self.cache_hmfp)

    def compile_options(self) -> tir.BuildOptions:
        return default_llm_build_options(
            num_layers=self.config.num_hidden_layers,
            cache_hmfp=self.cache_hmfp,
        )

    def build_graph_for_length(self, sequence_length: int) -> CraftGraphSpec:
        head_norm = None
        binding = self.kernel_binding("head_norm")
        if binding is not None:
            if binding.backend == "tk":
                if binding.bundle_dir is None:
                    raise ValueError("Qwen3 kernel replacement requires a prepared kernel bundle for each bucket")
                if (Path(binding.bundle_dir) / "model.json").is_file():
                    from .kernel_graph import final_norm_op

                    _, head_norm = bind_resolved_kernel(binding, expected_spec=final_norm_op(self.config).spec())
                else:
                    op = self.declare_kernels().get("head_norm")
                    if op is None:
                        raise ValueError("Qwen3 kernel replacement requires a prepared kernel bundle for each bucket")
                    head_norm = op.bind(binding.bundle_dir)
        else:
            if self.use_tiiny_kernels and (
                self.resolved_kernel_policy() is not None and self.resolved_kernel_policy().uses("head_norm")
            ):
                raise ValueError("Qwen3 kernel replacement requires a prepared kernel bundle for each bucket")
        fused_mlp = self.bind_packed_kernel(f"fused_mlp_s{sequence_length}")
        fused_mlp_last = self.bind_packed_kernel("fused_mlp_s1") if sequence_length > 1 else None
        fused_attn = self.bind_packed_kernel(f"fused_attn_s{sequence_length}")
        graph = Qwen3Graph(
            self.config,
            sequence_length,
            self.context_length,
            self.precision,
            head_norm=head_norm,
            fused_mlp=fused_mlp,
            fused_attn=fused_attn,
            fused_mlp_last=fused_mlp_last,
        )
        return CraftGraphSpec(
            component=self.component_name,
            bucket=sequence_length,
            name=self.graph_name(sequence_length),
            weight_group=self.component_name,
            program=graph.definition.program,
            registry=graph.definition.weight_registry,
            compile_options=self.compile_options(),
            packed_weights=graph.packed_weights,
        )

    def lookup_assets(self) -> dict[str, LookupAsset]:
        return token_embedding_asset(vocab_size=self.config.vocab_size, hidden_size=self.config.hidden_size)


def export_craft_bundle(
    *,
    model_dir: str,
    model_name: str,
    output_dir: str,
    cache_dir: str,
    context_length: int,
    input_sequence_lengths: tuple[int, ...] = (256, 1),
    int8: bool = False,
    quant_groups: dict[str, Any] | None = None,
    cache_hmfp: bool = True,
    expected_num_layers: int | None = None,
    debug_dir: str | None = None,
    use_tiiny_kernels: bool = False,
):
    """Build and materialize Qwen3's CraftBundle; the main pipeline owns publication."""
    pipeline = Qwen3CraftPipeline(
        model_dir=model_dir,
        model_name=model_name,
        context_length=context_length,
        input_sequence_lengths=input_sequence_lengths,
        int8=int8,
        quant_groups=quant_groups,
        cache_hmfp=cache_hmfp,
        expected_num_layers=expected_num_layers,
        use_tiiny_kernels=use_tiiny_kernels,
    )
    return pipeline.export_bundle(output_dir=output_dir, cache_dir=cache_dir, debug_dir=debug_dir)


def main(argv: list[str] | None = None):
    return run_pipeline_debug_cli(Qwen3CraftPipeline, argv=argv)


if __name__ == "__main__":
    main()
