"""Qwen4-MoE native Craft pipeline built on TextCraftPipeline."""

from __future__ import annotations

from functools import cached_property
from pathlib import Path
from typing import Any

import tiiny_ir as tir

from tiiny_craft.weights.registry import BindingRegistry
from tiiny_export.exporters.common.craft import (
    CraftGraphSpec,
    KernelCandidate,
    LookupAsset,
    TextCraftPipeline,
    bind_resolved_kernel,
    default_cpp_v2_build_options,
    default_llm_build_options,
    run_pipeline_debug_cli,
    token_embedding_asset,
)
from tiiny_export.exporters.common.craft.qwen_vision import export_vision_craft_bundle  # noqa: F401

from .graph import Qwen4MoeGraph, Qwen4MoePrecision
from .kernel_graph import (
    Qwen4MoeKernelStages,
    causal_attention_op,
    gdn_decode_op,
    moe_op,
    qsa_append_op,
    qsa_block_op,
    qsa_pool_op,
    qsa_prefill_op,
    qsa_select_op,
    supports_causal_attention,
    supports_gdn_decode,
    supports_moe,
    supports_qsa,
)
from .model import Qwen4MoeCraftConfig
from .weights import Qwen4MoeWeightResolver


BLOCK_NAMES = {
    "Qwen4MoeStreamExpand": "stream_expand",
    "Qwen4MoeRope": "rope",
    "Qwen4MoeLinearLayer": "linear_decoder",
    "Qwen4MoeLinearDecodeLayer": "linear_decoder",
    "Qwen4MoeLinearPLELayer": "linear_ple_decoder",
    "Qwen4MoeLinearPLEDecodeLayer": "linear_ple_decoder",
    "Qwen4MoeFullLayer": "full_decoder",
    "Qwen4MoeHead": "head",
}


class Qwen4MoeCraftPipeline(TextCraftPipeline):
    """Declare Qwen4-MoE hybrid linear/full-attention graphs with Hyper-Connections & PLE."""

    @cached_property
    def config(self) -> Qwen4MoeCraftConfig:
        cfg = Qwen4MoeCraftConfig.from_model_dir(self.model_dir)
        cfg.validate(context_length=self.context_length, sequence_lengths=self.input_sequence_lengths)
        if self.expected_num_layers is not None and cfg.num_hidden_layers != self.expected_num_layers:
            raise ValueError(f"checkpoint has {cfg.num_hidden_layers} layers, expected {self.expected_num_layers}")
        return cfg

    @cached_property
    def precision(self) -> Qwen4MoePrecision:
        return Qwen4MoePrecision.from_quant(int8=self.int8, quant_groups=self.quant_groups, cache_hmfp=self.cache_hmfp)

    def kernel_candidates(self) -> tuple[KernelCandidate, ...]:
        """Declare Qwen4-MoE tiiny-kernels candidates (MoE, GDN decode, QSA, and Causal Attention)."""
        candidates: list[KernelCandidate] = []
        has_decode = 1 in self.input_sequence_lengths

        if has_decode:
            gdn_ok, gdn_reason = supports_gdn_decode(self.config, 1)
            candidates.append(
                KernelCandidate(
                    key="gdn_decode",
                    component="gdn",
                    supported=gdn_ok,
                    op_factory=gdn_decode_op if gdn_ok else None,
                    reason=gdn_reason,
                )
            )

        for seq_len in self.input_sequence_lengths:
            moe_ok, moe_reason = supports_moe(self.config, self.precision, seq_len)
            moe_bits = self.precision.moe_weights
            shared_bits = self.precision.ffn_weights
            candidates.append(
                KernelCandidate(
                    key=f"moe_t{seq_len}",
                    component="moe",
                    supported=moe_ok,
                    op_factory=(lambda n=seq_len, mb=moe_bits, sb=shared_bits: moe_op(n, moe_bits=mb, shared_bits=sb))
                    if moe_ok
                    else None,
                    reason=moe_reason,
                )
            )

            qsa_ok, qsa_reason = supports_qsa(self.config, self.context_length, seq_len)
            qsa_group = f"qsa_t{seq_len}"
            candidates.append(
                KernelCandidate(
                    key=f"qsa_pool_t{seq_len}",
                    component="qsa",
                    supported=qsa_ok,
                    op_factory=(lambda n=seq_len: qsa_pool_op(n)) if qsa_ok else None,
                    reason=qsa_reason,
                    layout_group=qsa_group,
                )
            )
            if seq_len == 1:
                candidates.append(
                    KernelCandidate(
                        key="qsa_block_t1",
                        component="qsa",
                        supported=qsa_ok,
                        op_factory=qsa_block_op if qsa_ok else None,
                        reason=qsa_reason,
                        layout_group=qsa_group,
                    )
                )
            elif seq_len == 256:
                candidates.append(
                    KernelCandidate(
                        key="qsa_append_t256",
                        component="qsa",
                        supported=qsa_ok,
                        op_factory=qsa_append_op if qsa_ok else None,
                        reason=qsa_reason,
                        layout_group=qsa_group,
                    )
                )
                candidates.append(
                    KernelCandidate(
                        key="qsa_select_t256",
                        component="qsa",
                        supported=qsa_ok,
                        op_factory=qsa_select_op if qsa_ok else None,
                        reason=qsa_reason,
                        layout_group=qsa_group,
                    )
                )
                candidates.append(
                    KernelCandidate(
                        key="qsa_prefill_t256",
                        component="qsa",
                        supported=qsa_ok,
                        op_factory=qsa_prefill_op if qsa_ok else None,
                        reason=qsa_reason,
                        layout_group=qsa_group,
                    )
                )

            causal_ok, causal_reason = supports_causal_attention(self.config, self.context_length, seq_len)
            candidates.append(
                KernelCandidate(
                    key=f"causal_attn_t{seq_len}",
                    component="causal_attention",
                    supported=causal_ok,
                    op_factory=(lambda n=seq_len: causal_attention_op(n)) if causal_ok else None,
                    reason=causal_reason,
                )
            )

        return tuple(candidates)

    def _bind_candidate(self, key: str, expected_op: Any) -> tuple[Any | None, Any | None]:
        binding = self.kernel_binding(key)
        if binding is not None:
            if binding.backend != "tk":
                return None, None
            if binding.bundle_dir is None:
                raise ValueError(f"Qwen4 kernel {key!r} requires a prepared kernel bundle")
            spec, stage = bind_resolved_kernel(binding, expected_spec=expected_op.spec())
            return spec, stage
        policy = self.resolved_kernel_policy()
        if self.use_tiiny_kernels and policy is not None and policy.uses(key):
            raise ValueError(f"Qwen4 kernel {key!r} requires a prepared kernel bundle; call prepare_kernels() first")
        return None, None

    def _resolve_kernel_stages(self, sequence_length: int) -> Qwen4MoeKernelStages:
        if not self.use_tiiny_kernels:
            return Qwen4MoeKernelStages()

        moe_spec = moe_stage = None
        moe_layouts: tuple[Any, ...] = ()
        moe_ok, _ = supports_moe(self.config, self.precision, sequence_length)
        if moe_ok:
            op = moe_op(
                sequence_length,
                moe_bits=self.precision.moe_weights,
                shared_bits=self.precision.ffn_weights,
            )
            moe_spec, moe_stage = self._bind_candidate(f"moe_t{sequence_length}", op)
            if moe_stage is not None:
                moe_layouts = op.weight_layouts

        gdn_stage = None
        if sequence_length == 1 and supports_gdn_decode(self.config, 1)[0]:
            _, gdn_stage = self._bind_candidate("gdn_decode", gdn_decode_op())

        qsa_pool_spec = qsa_pool_stage = None
        qsa_block_spec = qsa_block_stage = None
        qsa_append_stage = qsa_select_stage = qsa_prefill_stage = qsa_prefill_spec = None
        if supports_qsa(self.config, self.context_length, sequence_length)[0]:
            qsa_pool_spec, qsa_pool_stage = self._bind_candidate(
                f"qsa_pool_t{sequence_length}", qsa_pool_op(sequence_length)
            )
            if sequence_length == 1:
                qsa_block_spec, qsa_block_stage = self._bind_candidate("qsa_block_t1", qsa_block_op())
            elif sequence_length == 256:
                _, qsa_append_stage = self._bind_candidate("qsa_append_t256", qsa_append_op())
                _, qsa_select_stage = self._bind_candidate("qsa_select_t256", qsa_select_op())
                qsa_prefill_spec, qsa_prefill_stage = self._bind_candidate("qsa_prefill_t256", qsa_prefill_op())

        causal_spec = causal_stage = None
        if supports_causal_attention(self.config, self.context_length, sequence_length)[0]:
            causal_spec, causal_stage = self._bind_candidate(
                f"causal_attn_t{sequence_length}", causal_attention_op(sequence_length)
            )

        return Qwen4MoeKernelStages(
            moe_stage=moe_stage,
            moe_spec=moe_spec,
            moe_weight_layouts=moe_layouts,
            gdn_decode_stage=gdn_stage,
            causal_attn_stage=causal_stage,
            causal_attn_spec=causal_spec,
            qsa_pool_stage=qsa_pool_stage,
            qsa_pool_spec=qsa_pool_spec,
            qsa_block_stage=qsa_block_stage,
            qsa_block_spec=qsa_block_spec,
            qsa_append_stage=qsa_append_stage,
            qsa_select_stage=qsa_select_stage,
            qsa_prefill_stage=qsa_prefill_stage,
            qsa_prefill_spec=qsa_prefill_spec,
        )

    def compile_options(self, *, use_cpp_v2: bool = False) -> tir.BuildOptions:
        if use_cpp_v2:
            return default_cpp_v2_build_options(flash_attention=0, jobs=8)
        return default_llm_build_options(
            num_layers=self.config.num_hidden_layers,
            cache_hmfp=self.cache_hmfp,
            opt_level=2,
            subgraph_level=0,
            intrinsic_mode=True,
            loop_layout=None,
        )

    def build_graph_for_length(self, sequence_length: int) -> CraftGraphSpec:
        kernel_stages = self._resolve_kernel_stages(sequence_length)
        built = Qwen4MoeGraph(
            self.config,
            sequence_length,
            self.context_length,
            self.precision,
            kernel_stages=kernel_stages if kernel_stages.any_active else None,
        ).build()
        return CraftGraphSpec(
            component=self.component_name,
            bucket=sequence_length,
            name=self.graph_name(sequence_length),
            weight_group=self.component_name,
            program=built.program,
            registry=built.registry,
            compile_options=self.compile_options(use_cpp_v2=kernel_stages.any_active),
            block_names=BLOCK_NAMES,
            packed_weights=built.packed_weights,
        )

    def compile(self, **kwargs):
        if self.config.hidden_size < 256:
            raise ValueError("native MoE compilation requires hidden_size >= 256")
        return super().compile(**kwargs)

    def create_resolver(
        self,
        weight_group: str,
        registry: BindingRegistry,
        params_cache_dir: Path,
    ) -> Qwen4MoeWeightResolver:
        del weight_group
        return Qwen4MoeWeightResolver(self.model_dir, registry, cache_dir=params_cache_dir)

    def lookup_assets(self) -> dict[str, LookupAsset]:
        return token_embedding_asset(
            vocab_size=self.config.vocab_size,
            hidden_size=self.config.hidden_size,
            source=f"{self.config.checkpoint_prefix}.embed_tokens.weight",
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
    pipeline = Qwen4MoeCraftPipeline(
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
    return run_pipeline_debug_cli(Qwen4MoeCraftPipeline, argv=argv)


if __name__ == "__main__":
    main()
