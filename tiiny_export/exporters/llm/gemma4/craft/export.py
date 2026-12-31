"""Gemma4 native Craft pipeline built on TextCraftPipeline."""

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
from tiiny_export.exporters.common.craft.gemma4_vision import (
    export_gemma4_vision_craft_bundle as export_vision_craft_bundle,  # noqa: F401
)

from .graph import Gemma4Graph, Gemma4Precision
from .model import Gemma4CraftConfig


class Gemma4CraftPipeline(TextCraftPipeline):
    """Declare Gemma4 text decoder buckets and scaled embedding lookup."""

    @cached_property
    def config(self) -> Gemma4CraftConfig:
        cfg = Gemma4CraftConfig.from_model_dir(self.model_dir)
        cfg.validate(context_length=self.context_length, sequence_lengths=self.input_sequence_lengths)
        if self.expected_num_layers is not None and cfg.num_hidden_layers != self.expected_num_layers:
            raise ValueError(f"checkpoint has {cfg.num_hidden_layers} layers, expected {self.expected_num_layers}")
        return cfg

    @cached_property
    def precision(self) -> Gemma4Precision:
        return Gemma4Precision.from_quant(int8=self.int8, quant_groups=self.quant_groups, cache_hmfp=self.cache_hmfp)

    def compile_options(self) -> tir.BuildOptions:
        return default_llm_build_options(
            num_layers=self.config.num_hidden_layers,
            cache_hmfp=self.cache_hmfp,
            opt_level=2,
            subgraph_level=0,
            loop_layout=None,
        )

    def kernel_candidates(self) -> tuple[KernelCandidate, ...]:
        """Declare fused Post-MoE, dense W4 MLP, and decode sliding-attention candidates."""
        cfg = self.config
        moe_options = dict(
            hidden_size=cfg.hidden_size,
            intermediate_size=cfg.moe_intermediate_size,
            num_experts=cfg.num_experts,
            top_k=cfg.top_k_experts,
            activation="gelu_tanh",
            norm_topk_prob=True,
            expert_scale=True,
            gemma4_post_moe=True,
            rms_norm_eps=cfg.rms_norm_eps,
            weight_bits=self.precision.moe_weights,
        )
        moe_ok = cfg.enable_moe_block
        mlp_ok = (
            cfg.enable_moe_block
            and self.precision.ffn_weights in (4, 5, 6, 7, 8)
            and 1024 < cfg.hidden_size <= 4096
            and cfg.hidden_size % 256 == 0
            and cfg.hidden_size % 1024 != 256
            and cfg.intermediate_size >= 512
            and (
                cfg.intermediate_size % 256 == 0
                or (cfg.intermediate_size >= 1088 and cfg.intermediate_size % 256 == 64)
            )
        )
        l0 = cfg.layers[0]
        homogeneous_sliding = all(
            layer.kind == "sliding_attention"
            and layer.head_dim == l0.head_dim
            and layer.num_key_value_heads == l0.num_key_value_heads
            and layer.rotary_factor == 1.0
            and layer.rope_type == "default"
            for layer in cfg.layers
        )
        attn_s1_ok = (
            moe_ok
            and homogeneous_sliding
            and self.precision.attention_weights in (4, 5, 6, 7, 8)
            and self.precision.attention_qkvp == 8
            and self.context_length >= 256
            and self.context_length % 256 == 0
            and 1024 < cfg.hidden_size <= 4096
            and cfg.hidden_size % 256 == 0
            and cfg.hidden_size % 1024 != 256
            and l0.head_dim == 256
            and cfg.sliding_window > 0
            and (cfg.num_experts != 128 or cfg.hidden_size == 2816)
            and cfg.num_attention_heads >= 2
            and cfg.num_attention_heads % 2 == 0
            and l0.num_key_value_heads >= 2
            and l0.num_key_value_heads % 2 == 0
            and cfg.num_attention_heads % l0.num_key_value_heads == 0
            and (cfg.num_attention_heads // 2) * l0.head_dim == 2048
        )
        candidates = []
        for seq in self.input_sequence_lengths:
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
                        graph_flags=("gemma4_post_moe",),
                    )
                )
            if 1 <= seq <= 256 and mlp_ok:

                def _make_mlp(s=seq):
                    from tiiny_kernels.ops.ffn.w4 import GenericW4MlpOp, W4MlpProblem

                    return GenericW4MlpOp(
                        W4MlpProblem(
                            rows=s,
                            hidden_size=cfg.hidden_size,
                            intermediate_size=cfg.intermediate_size,
                            activation="gelu_tanh",
                            fuse_norm=True,
                            rms_norm_eps=cfg.rms_norm_eps,
                            post_norm=True,
                            add_residual=False,
                            weight_bits=self.precision.ffn_weights,
                        )
                    )

                candidates.append(
                    KernelCandidate(
                        key=f"dense_mlp_s{seq}",
                        component=f"layer_dense_mlp.{seq}",
                        supported=True,
                        op_factory=_make_mlp,
                        graph_flags=("fuse_norm", "post_norm", "add_residual"),
                    )
                )
            if seq == 1 and attn_s1_ok:
                l0 = cfg.layers[0]

                def _make_attn(hd=l0.head_dim, hkv=l0.num_key_value_heads):
                    from tiiny_kernels.ops.attention.fused_w4 import FusedW4AttentionOp, FusedW4AttnProblem

                    return FusedW4AttentionOp(
                        FusedW4AttnProblem(
                            rows=1,
                            context_length=self.context_length,
                            hidden_size=cfg.hidden_size,
                            num_heads=cfg.num_attention_heads,
                            num_kv_heads=hkv,
                            head_dim=hd,
                            rms_norm_eps=cfg.rms_norm_eps,
                            q_scale=1.0,
                            v_norm=True,
                            post_attn_norm=True,
                            add_residual=True,
                            cache_hmfp=False,
                            sliding_window=cfg.sliding_window,
                            fuse_gemma4_router=(cfg.num_experts == 128),
                            num_experts=cfg.num_experts if cfg.num_experts == 128 else 0,
                            weight_bits=self.precision.attention_weights,
                            router_weight_bits=(self.precision.moe_weights if cfg.num_experts == 128 else None),
                        )
                    )

                candidates.append(
                    KernelCandidate(
                        key="fused_attn_s1",
                        component="layer_attn_norm.1",
                        supported=True,
                        op_factory=_make_attn,
                        requires=("routed_moe_s1",),
                        graph_flags=("fuse_gemma4_router",),
                    )
                )
        return tuple(candidates)

    def build_graph_for_length(self, sequence_length: int) -> CraftGraphSpec:
        routed_moe = self.bind_packed_kernel(f"routed_moe_s{sequence_length}")
        dense_mlp = self.bind_packed_kernel(f"dense_mlp_s{sequence_length}")
        fused_attn = (
            self.bind_packed_kernel("fused_attn_s1") if sequence_length == 1 and routed_moe is not None else None
        )
        graph = Gemma4Graph(
            self.config,
            sequence_length,
            self.context_length,
            self.precision,
            routed_moe=routed_moe,
            dense_mlp=dense_mlp,
            fused_attn=fused_attn,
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

    def lookup_assets(self) -> dict[str, LookupAsset]:
        return token_embedding_asset(
            vocab_size=self.config.vocab_size,
            hidden_size=self.config.hidden_size,
            source=f"{self.config.checkpoint_prefix}.embed_tokens.weight",
            scale=self.config.hidden_size**0.5,
        )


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
    """Build and materialize Gemma4's CraftBundle; the main pipeline owns publication."""
    pipeline = Gemma4CraftPipeline(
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
    return run_pipeline_debug_cli(Gemma4CraftPipeline, argv=argv)


if __name__ == "__main__":
    main()
