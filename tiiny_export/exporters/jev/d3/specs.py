"""Export specifications for the D3 decision model."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from math import isqrt
from pathlib import Path

from tiiny_export.exporters.common.text_exporter import TextLLMExporterConfig


PREFILL_CAPACITY = 4096
PREFILL_WINDOW = 256
CONTEXT_LENGTH = PREFILL_CAPACITY
TOKEN_EMBEDDING = "token_embedding.safetensors"
PATCH_SIZE = 16
MERGE_SIZE = 2


def validate_prefill(lengths: tuple[int, ...], window: int, context_length: int) -> None:
    if len(lengths) != 1:
        raise ValueError("D3 requires one dynamic prefill bucket")
    if window <= 0 or window % 64:
        raise ValueError("D3 window must be a positive multiple of 64")
    if lengths[0] <= 0 or lengths[0] % window or lengths[0] > context_length:
        raise ValueError("D3 capacity must fit the context and contain a whole number of windows")


@dataclass(frozen=True, kw_only=True)
class D3Config(TextLLMExporterConfig):
    """One prompt capacity with dynamic execution inside the graph."""

    context_length: int = CONTEXT_LENGTH
    input_sequence_lengths: tuple[int, ...] = (PREFILL_CAPACITY,)
    prefill_window: int = PREFILL_WINDOW
    llm_layers: int = 64
    embeddings: dict[str, str] = field(default_factory=lambda: {TOKEN_EMBEDDING: TOKEN_EMBEDDING})
    # Area equivalent of D3's 1,638,400-pixel budget per image.
    image_sizes: tuple[str, ...] = ("1280:1280",)
    vision_layers: int = 27

    def __post_init__(self) -> None:
        validate_prefill(self.input_sequence_lengths, self.prefill_window, self.context_length)


MODELS: dict[str, D3Config] = {"d3": D3Config(model_dir="vllm-sr/d3")}


def get_vision_metadata(model_dir: str | Path) -> dict[str, int]:
    config = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    vision = config.get("vision_config")
    if not isinstance(vision, dict):
        raise ValueError("D3 requires a checkpoint with vision_config")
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
        raise ValueError("D3 vision dimensions must be positive")
    if metadata["patch_size"] != PATCH_SIZE or metadata["spatial_merge_size"] != MERGE_SIZE:
        raise ValueError("D3 vision patch and merge sizes must match the compiled image capacity")
    if metadata["temporal_patch_size"] != 2:
        raise ValueError("D3 vision export requires temporal_patch_size=2")
    side = isqrt(metadata["num_position_embeddings"])
    if side * side != metadata["num_position_embeddings"]:
        raise ValueError("D3 learned position embeddings must form a square grid")
    if metadata["hidden_size"] % (4 * metadata["num_heads"]):
        raise ValueError("D3 vision head dimension must be divisible by four")
    if metadata["out_hidden_size"] != int(config["text_config"]["hidden_size"]):
        raise ValueError("Vision merger output must match the text embedding width")
    metadata["image_token_id"] = int(config["image_token_id"])
    metadata["vision_start_token_id"] = int(config["vision_start_token_id"])
    return metadata
