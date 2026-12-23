"""Tokenizer and image processor asset checks for KnowLine Qwen3.5 packages."""

from __future__ import annotations

from pathlib import Path


def validate_tokenizer_files(model_dir: str) -> None:
    """Require the local tokenizer and processor files needed by a self-contained KnowLine package."""
    for name in ("tokenizer.json", "tokenizer_config.json", "preprocessor_config.json"):
        if not (Path(model_dir) / name).is_file():
            raise FileNotFoundError(f"KnowLine runtime package requires {name}")
