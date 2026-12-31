"""Tokenizer, decision metadata and image processor files for D3."""

from __future__ import annotations

import json
import shutil
from math import isfinite
from pathlib import Path
from typing import Any

from tiiny_export.core.io import write_json
from tiiny_export.exporters.common.craft_vision_specs import qwen_capacity_and_window

from .specs import MERGE_SIZE, PATCH_SIZE, D3Config


_REQUIRED_FILES = ("config.json", "decision_config.json", "tokenizer.json", "tokenizer_config.json")
_OPTIONAL_FILES = ("chat_template.jinja", "merges.txt", "vocab.json", "video_preprocessor_config.json")


def load_decision_config(model_dir: Path) -> dict[str, Any]:
    """Check the same decision format during graph construction and package-only export."""
    decision = json.loads((model_dir / "decision_config.json").read_text(encoding="utf-8"))
    if not isinstance(decision, dict):
        raise ValueError("D3 decision_config.json must contain an object")
    if decision.get("format_version") != 1 or decision.get("format_id") != "d3-code-readout-v1":
        raise ValueError("Unsupported D3 decision_config.json format")
    if decision.get("prompt", "d3") != "d3":
        raise ValueError("D3 requires prompt='d3'")
    if decision.get("attention_mode") != "noncausal_full_attention" or decision.get("pooling") != "last":
        raise ValueError("D3 requires noncausal full attention and last-token pooling")
    temperature = float(decision.get("temperature", 1.0))
    if not isfinite(temperature) or temperature <= 0:
        raise ValueError("D3 decision temperature must be finite and positive")
    return decision


def validate_tokenizer_files(model_dir: str) -> None:
    root = Path(model_dir)
    for name in (*_REQUIRED_FILES, "preprocessor_config.json"):
        if not (root / name).is_file():
            raise FileNotFoundError(f"D3 runtime package requires {name}")
    if not (root / "chat_template.jinja").is_file():
        tokenizer = json.loads((root / "tokenizer_config.json").read_text(encoding="utf-8"))
        if not tokenizer.get("chat_template"):
            raise ValueError("D3 requires chat_template.jinja or a tokenizer chat template")
    load_decision_config(root)


def copy_runtime_assets(*, model_dir: str, output_dir: str, model_name: str, cfg: D3Config) -> None:
    validate_tokenizer_files(model_dir)
    root = Path(model_dir)
    target = Path(output_dir) / model_name

    # D3 overrides the HF image processor's pixel budget. Match the compiled ViT in the package only.
    processor = json.loads((root / "preprocessor_config.json").read_text(encoding="utf-8"))
    max_patches, _, _ = qwen_capacity_and_window(
        image_sizes=cfg.image_sizes, patch_size=PATCH_SIZE, merge_size=MERGE_SIZE
    )
    processor["size"]["longest_edge"] = max_patches * PATCH_SIZE**2

    # The original model manifest and shard index refer to checkpoint weights outside the package.
    target.mkdir(parents=True, exist_ok=True)
    for name in (*_REQUIRED_FILES, *_OPTIONAL_FILES):
        # A stale standalone chat template overrides the current tokenizer's embedded template.
        if name in _OPTIONAL_FILES and not (root / name).is_file():
            (target / name).unlink(missing_ok=True)
        else:
            shutil.copy2(root / name, target / name)
    write_json(target / "preprocessor_config.json", processor)
