"""Dynamic D3 text and Qwen vision pipelines for native Craft export."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import replace
from functools import cached_property
from pathlib import Path
from typing import Any

from safetensors.torch import save_file

from tiiny_craft.weights.registry import BindingRegistry
from tiiny_export.exporters.common.component_spec import CraftBundle
from tiiny_export.exporters.common.craft import (
    CraftGraphSpec,
    LookupAsset,
    QuantPrecision,
    TextCraftPipeline,
    default_cpp_v2_build_options,
    run_pipeline_debug_cli,
    token_embedding_asset,
)
from tiiny_export.exporters.common.craft.qwen_vision import QwenDynamicVisionConfig, QwenDynamicVisionPipeline
from tiiny_export.exporters.common.craft_vision_specs import qwen_capacity_and_window

from ..specs import MERGE_SIZE, MODELS, PATCH_SIZE, TOKEN_EMBEDDING, get_vision_metadata, validate_prefill
from .graph import D3Graph
from .model import D3CraftConfig, D3Readout
from .weights import D3WeightResolver


_DEFAULT = MODELS["d3"]
_, _PATCH_CAPACITY, _ = qwen_capacity_and_window(
    image_sizes=_DEFAULT.image_sizes, patch_size=PATCH_SIZE, merge_size=MERGE_SIZE
)


class D3CraftPipeline(TextCraftPipeline):
    """Export one full-prompt graph with active-length loops inside each layer."""

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str,
        context_length: int = _DEFAULT.context_length,
        input_sequence_lengths: Sequence[int] = _DEFAULT.input_sequence_lengths,
        prefill_window: int = _DEFAULT.prefill_window,
        int8: bool = False,
        quant_groups: dict[str, Any] | None = None,
        cache_hmfp: bool = True,
        expected_num_layers: int | None = _DEFAULT.llm_layers,
    ) -> None:
        super().__init__(
            model_dir=model_dir,
            model_name=model_name,
            context_length=context_length,
            input_sequence_lengths=input_sequence_lengths,
            int8=int8,
            quant_groups=quant_groups,
            cache_hmfp=cache_hmfp,
            expected_num_layers=expected_num_layers,
        )
        self.prefill_window = prefill_window
        validate_prefill(self.input_sequence_lengths, self.prefill_window, self.context_length)

    def worker_kwargs(self) -> dict[str, Any]:
        return {**super().worker_kwargs(), "prefill_window": self.prefill_window}

    @cached_property
    def config(self) -> D3CraftConfig:
        cfg = D3CraftConfig.from_model_dir(self.model_dir)
        if self.expected_num_layers is not None and cfg.num_hidden_layers != self.expected_num_layers:
            raise ValueError(f"checkpoint has {cfg.num_hidden_layers} layers, expected {self.expected_num_layers}")
        decision = json.loads((self.model_dir / "decision_config.json").read_text(encoding="utf-8"))
        if decision.get("attention_mode") != "noncausal_full_attention" or decision.get("pooling") != "last":
            raise ValueError("D3 requires noncausal full attention and last-token pooling")
        if any(len(decision.get(key, ())) != D3Readout.num_codes for key in ("codes", "token_ids")):
            raise ValueError(f"D3 requires {D3Readout.num_codes} answer codes and token IDs")
        return cfg

    @cached_property
    def precision(self) -> QuantPrecision:
        return QuantPrecision.from_quant(int8=self.int8, quant_groups=self.quant_groups, cache_hmfp=self.cache_hmfp)

    def build_graph_for_length(self, sequence_length: int) -> CraftGraphSpec:
        built = D3Graph(
            config=self.config,
            capacity=sequence_length,
            window=self.prefill_window,
            context_length=self.context_length,
            precision=self.precision,
        ).build()
        return CraftGraphSpec(
            component=self.component_name,
            bucket=sequence_length,
            name=self.graph_name(sequence_length),
            weight_group=self.component_name,
            program=built.program,
            registry=built.registry,
            # HMFP8 is internal to the attention workspace. There is no decoder cache ABI.
            compile_options=default_cpp_v2_build_options(flash_attention=2),
            inputs=built.inputs,
            outputs=built.outputs,
        )

    def create_resolver(
        self,
        weight_group: str,
        registry: BindingRegistry,
        params_cache_dir: Path,
    ) -> D3WeightResolver:
        return D3WeightResolver(self.model_dir, registry, cache_dir=params_cache_dir)

    def lookup_assets(self) -> dict[str, LookupAsset]:
        return token_embedding_asset(
            vocab_size=self.config.vocab_size,
            hidden_size=self.config.hidden_size,
            source="language_model.embed_tokens.weight",
            filename=TOKEN_EMBEDDING,
        )

    def materialize_assets(
        self,
        weight_group: str,
        resolver: D3WeightResolver,
        bundle_root: Path,
    ) -> dict[str, dict[str, str]]:
        if weight_group != self.component_name:
            return {}
        asset = self.lookup_assets()[TOKEN_EMBEDDING]
        table = resolver.token_embedding(asset.source, asset.shape)
        bundle_root.mkdir(parents=True, exist_ok=True)
        save_file({asset.target_key: table}, bundle_root / TOKEN_EMBEDDING)
        return {self.component_name: {TOKEN_EMBEDDING: TOKEN_EMBEDDING}}


class D3VisionPipeline(QwenDynamicVisionPipeline):
    """Reuse the Qwen dynamic ViT with D3's unprefixed checkpoint keys."""

    def __init__(
        self,
        *,
        patch_capacity: int = _PATCH_CAPACITY,
        expected_num_layers: int | None = _DEFAULT.vision_layers,
        **kwargs: Any,
    ) -> None:
        super().__init__(patch_capacity=patch_capacity, expected_num_layers=expected_num_layers, **kwargs)

    def config(self) -> QwenDynamicVisionConfig:
        get_vision_metadata(self.model_dir)
        return replace(super().config(), checkpoint_prefix="visual")


def export_craft_bundle(
    *,
    model_dir: str,
    model_name: str,
    output_dir: str,
    cache_dir: str,
    debug_dir: str | None = None,
    **options: Any,
) -> CraftBundle:
    pipeline = D3CraftPipeline(model_dir=model_dir, model_name=model_name, **options)
    return pipeline.export_bundle(output_dir=output_dir, cache_dir=cache_dir, debug_dir=debug_dir)


def export_vision_craft_bundle(
    *,
    model_dir: str,
    model_name: str,
    output_dir: str,
    cache_dir: str,
    debug_dir: str | None = None,
    **options: Any,
) -> CraftBundle:
    pipeline = D3VisionPipeline(model_dir=model_dir, model_name=model_name, **options)
    return pipeline.export_bundle(output_dir=output_dir, cache_dir=cache_dir, debug_dir=debug_dir)


def main(argv: list[str] | None = None):
    return run_pipeline_debug_cli(
        D3CraftPipeline,
        argv=argv,
        sequence_lengths=_DEFAULT.input_sequence_lengths,
        context_length=_DEFAULT.context_length,
    )


if __name__ == "__main__":
    main()
