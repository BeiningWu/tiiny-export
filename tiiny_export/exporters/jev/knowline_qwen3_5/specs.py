"""Export specifications for the dense Qwen3.5 family of KnowLine decision models."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from math import isqrt
from pathlib import Path

from tiiny_export.exporters.common.text_exporter import TextLLMExporterConfig


PREFILL_LENGTH = 256
CONTEXT_LENGTH = 65536


@dataclass(frozen=True, kw_only=True)
class KnowLineConfig(TextLLMExporterConfig):
    """Dynamic vision encoder and a single text prefill bucket for decision scoring."""

    context_length: int = CONTEXT_LENGTH
    input_sequence_lengths: tuple[int, ...] = (PREFILL_LENGTH,)
    llm_layers: int
    embeddings: dict[str, str] = field(
        default_factory=lambda: {"token_embedding.safetensors": "token_embedding.safetensors"}
    )
    image_sizes: tuple[str, ...] = ("768:768",)

    def __post_init__(self) -> None:
        if self.input_sequence_lengths != (PREFILL_LENGTH,):
            raise ValueError(f"KnowLine requires a single {PREFILL_LENGTH}-token prefill bucket")


MODELS: dict[str, KnowLineConfig] = {
    "knowline_0.8b_gen1": KnowLineConfig(model_dir="PelaAI/KnowLine-0.8B-Gen1", llm_layers=24),
    "knowline_2b_gen1": KnowLineConfig(model_dir="PelaAI/KnowLine-2B-Gen1", llm_layers=24),
    "knowline_4b_gen1": KnowLineConfig(model_dir="PelaAI/KnowLine-4B-Gen1", llm_layers=32),
    "knowline_4b_gen2": KnowLineConfig(model_dir="PelaAI/KnowLine-4B-Gen2", llm_layers=32),
    "knowline_4b_gen3": KnowLineConfig(model_dir="PelaAI/KnowLine-4B-Gen3", llm_layers=32),
    "knowline_4b_gen4": KnowLineConfig(model_dir="PelaAI/KnowLine-4B-Gen4", llm_layers=32),
    "knowline_4b_gen5": KnowLineConfig(model_dir="PelaAI/KnowLine-4B-Gen5", llm_layers=32),
    "knowline_4b_gen5_5": KnowLineConfig(model_dir="PelaAI/KnowLine-4B-Gen5.5", llm_layers=32),
    "knowline_9b_gen1": KnowLineConfig(model_dir="PelaAI/KnowLine-9B-Gen1", llm_layers=32),
    "knowline_9b_gen2": KnowLineConfig(model_dir="PelaAI/KnowLine-9B-Gen2", llm_layers=32),
}


def get_vision_metadata(model_dir: str) -> dict[str, int]:
    config = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    vision = config.get("vision_config")
    if not isinstance(vision, dict):
        raise ValueError("KnowLine requires a checkpoint with vision_config")
    metadata = {
        name: int(vision[name])
        for name in (
            "depth",
            "hidden_size",
            "num_heads",
            "patch_size",
            "temporal_patch_size",
            "in_channels",
            "spatial_merge_size",
            "num_position_embeddings",
            "out_hidden_size",
        )
    }
    if any(value <= 0 for value in metadata.values()):
        raise ValueError("KnowLine vision dimensions must be positive")
    if metadata["temporal_patch_size"] != 2:
        raise ValueError("KnowLine vision export requires temporal_patch_size=2")
    side = isqrt(metadata["num_position_embeddings"])
    if side * side != metadata["num_position_embeddings"]:
        raise ValueError("KnowLine learned position embeddings must form a square grid")
    if metadata["hidden_size"] % (4 * metadata["num_heads"]):
        raise ValueError("KnowLine vision head dimension must be divisible by four")
    if metadata["out_hidden_size"] != int(config["text_config"]["hidden_size"]):
        raise ValueError("Vision merger output must match the text embedding width")
    metadata["image_token_id"] = int(config["image_token_id"])
    metadata["vision_start_token_id"] = int(config["vision_start_token_id"])
    return metadata
