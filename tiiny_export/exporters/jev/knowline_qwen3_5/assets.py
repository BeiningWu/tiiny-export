"""Tokenizer, image processor and scoring assets for KnowLine Qwen3.5 packages."""

from __future__ import annotations

from pathlib import Path

from tiiny_export.core.postprocess import copy_tokenizer_files


def validate_tokenizer_files(model_dir: str) -> None:
    """Require the local tokenizer and processor files needed by a self-contained KnowLine package."""
    for name in ("tokenizer.json", "tokenizer_config.json", "preprocessor_config.json"):
        if not (Path(model_dir) / name).is_file():
            raise FileNotFoundError(f"KnowLine runtime package requires {name}")


def copy_runtime_assets(*, model_dir: str, output_dir: str, model_name: str) -> None:
    validate_tokenizer_files(model_dir)
    target = Path(output_dir) / model_name
    copy_tokenizer_files(model_dir, str(target))
    # A reused package must not inherit calibration from an earlier checkpoint.
    if not (Path(model_dir) / "temperatures.json").is_file():
        (target / "temperatures.json").unlink(missing_ok=True)
