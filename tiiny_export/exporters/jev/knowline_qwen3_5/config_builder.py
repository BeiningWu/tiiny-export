"""Runtime configuration for KnowLine decision scoring with dynamic vision and chunked prefill."""

from __future__ import annotations

from math import isqrt
from typing import Any

from tiiny_export.exporters.common.component_spec import ArtifactRegistry
from tiiny_export.exporters.common.craft.dynamic import ceil_multiple, relpath_or_same, required_hmm
from tiiny_export.exporters.common.craft_vision_specs import (
    apply_dynamic_vision_config,
    qwen_capacity_and_window,
)

from .specs import KnowLineConfig, get_vision_metadata


class KnowLineConfigBuilder:
    def __init__(self, *, model_name: str, model_dir: str, cfg: KnowLineConfig, output_dir: str) -> None:
        self.model_name = model_name
        self.model_dir = model_dir
        self.cfg = cfg
        self.output_dir = output_dir

    def _required_artifact(self, path: str | None, *, label: str) -> str:
        if not path:
            raise RuntimeError(f"Missing Craft {label}")
        return relpath_or_same(path, self.output_dir)

    def build(self, *, artifact_registry: ArtifactRegistry) -> dict[str, Any]:
        if len(self.cfg.input_sequence_lengths) != 1:
            raise RuntimeError("KnowLine requires exactly one prefill bucket")
        (prefill_length,) = self.cfg.input_sequence_lengths

        if artifact_registry.get_craft_component("llm") is None:
            raise RuntimeError("Missing materialized Craft llm component")
        prefill_path = required_hmm(artifact_registry, "llm", prefill_length, self.output_dir)
        prefill_ports_path = self._required_artifact(
            artifact_registry.get_craft_port("llm", prefill_length), label=f"llm[{prefill_length}] port metadata"
        )
        components = ("llm", "vision_encoder")
        manifests = artifact_registry.get_weight_manifests(components)
        weight_manifests = {
            name: self._required_artifact(manifests.get(name), label=f"{name} weight manifest") for name in components
        }

        metadata = get_vision_metadata(self.model_dir)
        merge_size = metadata["spatial_merge_size"]
        head_dim = metadata["hidden_size"] // metadata["num_heads"]
        document: dict[str, Any] = {
            "model_name": self.model_name,
            "backend": "craft",
            "context_length": self.cfg.context_length,
            "prefill_length": prefill_length,
            "prefill_path": prefill_path,
            "prefill_ports_path": prefill_ports_path,
            "weight_manifests": weight_manifests,
            "embedding_path": self.cfg.embeddings["token_embedding.safetensors"],
            "tokenizer_dir": self.model_name,
            "hf_model_path": self.model_name,
            "image_token_id": metadata["image_token_id"],
            "spatial_merge_size": merge_size,
            "vision_head_dim": head_dim,
            "vision_aligned_head_dim": ceil_multiple(head_dim, 64),
        }
        max_patches, patch_capacity, window = qwen_capacity_and_window(
            image_sizes=self.cfg.image_sizes,
            patch_size=metadata["patch_size"],
            merge_size=merge_size,
        )
        return apply_dynamic_vision_config(
            document,
            artifact_registry=artifact_registry,
            output_dir=self.output_dir,
            family="qwen_vl",
            patch_capacity=patch_capacity,
            window=window,
            max_patch_tokens=max_patches,
            max_image_tokens=max_patches // merge_size**2,
            extra_model={"num_grid_per_side": isqrt(metadata["num_position_embeddings"])},
        )
