"""Qwen3-MoE native Craft pipeline built on TextCraftPipeline."""

from __future__ import annotations

from functools import cached_property
from typing import Any

import tiiny_ir as tir

from tiiny_export.exporters.common.craft import (
    CraftGraphSpec,
    KernelCandidate,
    LookupAsset,
    TextCraftPipeline,
    default_llm_build_options,
    run_pipeline_debug_cli,
    token_embedding_asset,
)

from .graph import Qwen3MoeGraph, Qwen3MoePrecision
from .model import Qwen3MoeCraftConfig


class Qwen3MoeCraftPipeline(TextCraftPipeline):
    """Declare Qwen3-MoE prefill/decode graphs, compile options, and embedding lookup."""

    @cached_property
    def config(self) -> Qwen3MoeCraftConfig:
        cfg = Qwen3MoeCraftConfig.from_model_dir(self.model_dir)
        cfg.validate(context_length=self.context_length, sequence_lengths=self.input_sequence_lengths)
        if self.expected_num_layers is not None and cfg.num_hidden_layers != self.expected_num_layers:
            raise ValueError(f"checkpoint has {cfg.num_hidden_layers} layers, expected {self.expected_num_layers}")
        return cfg

    @cached_property
    def precision(self) -> Qwen3MoePrecision:
        return Qwen3MoePrecision.from_quant(int8=self.int8, quant_groups=self.quant_groups, cache_hmfp=self.cache_hmfp)

    def compile_options(self) -> tir.BuildOptions:
        return default_llm_build_options(
            num_layers=self.config.num_hidden_layers,
            cache_hmfp=self.cache_hmfp,
        )

    def kernel_candidates(self) -> tuple[KernelCandidate, ...]:
        """Declare fused attention+router and residual-fused MoE candidates for s=1 and s=256."""
        cfg = self.config
        moe_options = dict(
            hidden_size=cfg.hidden_size,
            intermediate_size=cfg.moe_intermediate_size,
            num_experts=cfg.num_experts,
            top_k=cfg.num_experts_per_tok,
            activation="silu",
            norm_topk_prob=cfg.norm_topk_prob,
            expert_scale=False,
            add_residual=True,
            weight_bits=self.precision.moe_weights,
        )
        moe_ok = cfg.hidden_act == "silu"
        attn_ok = (
            self.precision.attention_weights in (4, 5, 6, 7, 8)
            and self.precision.attention_qkvp == 8
            and moe_ok
            and self.context_length >= 256
            and self.context_length % 256 == 0
            and cfg.hidden_size == 2048
            and cfg.head_dim == 128
            and cfg.num_attention_heads >= 2
            and cfg.num_attention_heads % 2 == 0
            and cfg.num_key_value_heads >= 4
            and cfg.num_key_value_heads % 4 == 0
            and cfg.num_attention_heads % cfg.num_key_value_heads == 0
            and all(s in (1, 256) for s in self.input_sequence_lengths)
            and (cfg.num_attention_heads // 2) * cfg.head_dim == 2048
            and cfg.num_experts == 128
        )
        candidates = []
        seq_set = set(self.input_sequence_lengths)
        moe_seqs = (
            (*self.input_sequence_lengths, 1)
            if (any(s > 1 for s in seq_set) and 1 not in seq_set)
            else self.input_sequence_lengths
        )
        for seq in moe_seqs:
            if 1 <= seq <= 256 and moe_ok:

                def _make_moe(s=seq):
                    from tiiny_kernels.ops.moe.generic import GenericMoEOp, MoEProblem

                    return GenericMoEOp(MoEProblem(rows=s, **moe_options))

                candidates.append(
                    KernelCandidate(
                        key=f"routed_moe_s{seq}",
                        component=f"layer_experts.{seq}",
                        supported=True,
                        op_factory=_make_moe,
                        support_check=lambda s=seq: self._check_routed_moe(s, **moe_options),
                        graph_flags=("add_residual",),
                    )
                )
        for seq in self.input_sequence_lengths:
            if seq in (1, 256) and attn_ok:

                def _make_attn_rt(s=seq):
                    from tiiny_kernels.ops.attention.fused_w4 import FusedW4AttentionOp, FusedW4AttnProblem

                    return FusedW4AttentionOp(
                        FusedW4AttnProblem(
                            rows=s,
                            context_length=self.context_length,
                            hidden_size=cfg.hidden_size,
                            num_heads=cfg.num_attention_heads,
                            num_kv_heads=cfg.num_key_value_heads,
                            head_dim=cfg.head_dim,
                            rms_norm_eps=cfg.rms_norm_eps,
                            cache_hmfp=self.precision.cache_hmfp,
                            fuse_post_norm_router=True,
                            num_experts=cfg.num_experts,
                            weight_bits=self.precision.attention_weights,
                            router_weight_bits=self.precision.moe_weights,
                        )
                    )

                candidates.append(
                    KernelCandidate(
                        key=f"fused_attn_rt_s{seq}",
                        component=f"layer_attend.{seq}",
                        supported=True,
                        op_factory=_make_attn_rt,
                        requires=(f"routed_moe_s{seq}",),
                        layout_group="attention_cache",
                        graph_flags=(),
                    )
                )
                if seq > 1:

                    def _make_attn_plain(s=seq):
                        from tiiny_kernels.ops.attention.fused_w4 import FusedW4AttentionOp, FusedW4AttnProblem

                        return FusedW4AttentionOp(
                            FusedW4AttnProblem(
                                rows=s,
                                context_length=self.context_length,
                                hidden_size=cfg.hidden_size,
                                num_heads=cfg.num_attention_heads,
                                num_kv_heads=cfg.num_key_value_heads,
                                head_dim=cfg.head_dim,
                                rms_norm_eps=cfg.rms_norm_eps,
                                cache_hmfp=self.precision.cache_hmfp,
                                fuse_post_norm_router=False,
                                weight_bits=self.precision.attention_weights,
                            )
                        )

                    candidates.append(
                        KernelCandidate(
                            key=f"fused_attn_plain_s{seq}",
                            component=f"layer_attend_plain.{seq}",
                            supported=True,
                            op_factory=_make_attn_plain,
                            requires=("routed_moe_s1",),
                            layout_group="attention_cache",
                            graph_flags=(),
                        )
                    )
        return tuple(candidates)

    def build_graph_for_length(self, sequence_length: int) -> CraftGraphSpec:
        routed_moe = self.bind_packed_kernel(f"routed_moe_s{sequence_length}")
        fused_attn_rt = self.bind_packed_kernel(f"fused_attn_rt_s{sequence_length}") if routed_moe is not None else None
        fused_attn_plain = None
        routed_moe_last = (
            self.bind_packed_kernel("routed_moe_s1") if sequence_length > 1 and routed_moe is not None else None
        )
        if sequence_length > 1 and fused_attn_rt is not None:
            fused_attn_plain = self.bind_packed_kernel(f"fused_attn_plain_s{sequence_length}")
            if fused_attn_plain is None or routed_moe_last is None:
                fused_attn_rt = None
                fused_attn_plain = None
        graph = Qwen3MoeGraph(
            self.config,
            sequence_length,
            self.context_length,
            self.precision,
            routed_moe=routed_moe,
            fused_attn_rt=fused_attn_rt,
            fused_attn_plain=fused_attn_plain,
            routed_moe_last=routed_moe_last,
        )
        return CraftGraphSpec(
            component=self.component_name,
            bucket=sequence_length,
            name=self.graph_name(sequence_length),
            weight_group=self.component_name,
            program=graph.build_program(),
            registry=graph.weight_registry(),
            compile_options=self.compile_options(),
            packed_weights=graph.packed_weights,
        )

    def compile(self, **kwargs):
        if self.config.hidden_size < 256:
            raise ValueError("native Qwen3-MoE compilation requires hidden_size >= 256 for the MoE kernel")
        return super().compile(**kwargs)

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
    """Build and materialize Qwen3-MoE's CraftBundle; the main pipeline owns publication."""
    pipeline = Qwen3MoeCraftPipeline(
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
    return run_pipeline_debug_cli(Qwen3MoeCraftPipeline, argv=argv)


if __name__ == "__main__":
    main()
