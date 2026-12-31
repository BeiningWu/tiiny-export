"""Tokenizer, decision metadata and image processor files for D3."""

from __future__ import annotations

import itertools
import json
import shutil
import string
from math import isfinite
from pathlib import Path

from tiiny_export.core.io import write_json
from tiiny_export.exporters.common.craft_vision_specs import qwen_capacity_and_window

from .specs import MERGE_SIZE, NUM_ANSWER_CODES, PATCH_SIZE, D3Config


_REQUIRED_FILES = ("config.json", "decision_config.json", "tokenizer.json", "tokenizer_config.json")
_OPTIONAL_FILES = ("chat_template.jinja", "merges.txt", "vocab.json", "video_preprocessor_config.json")


def validate_decision_config(model_dir: Path) -> None:
    """Verify the readout row order against the local tokenizer before compilation or packaging."""
    from transformers import AutoTokenizer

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
    codes, ids = decision.get("codes"), decision.get("token_ids")
    if (
        not isinstance(codes, list)
        or not isinstance(ids, list)
        or len(codes) != NUM_ANSWER_CODES
        or len(ids) != len(codes)
    ):
        raise ValueError(f"D3 requires {NUM_ANSWER_CODES} answer codes and token IDs")
    if not all(type(token) is int for token in ids):
        raise ValueError("D3 token IDs must be integers")

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    prefix = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Choose an option."}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    # Match the runtime's first 255 distinct single-token continuations in A..Z, AA..ZZ order.
    letters = string.ascii_uppercase
    seen = set()
    for code in itertools.chain(letters, map("".join, itertools.product(letters, repeat=2))):
        tokens = tokenizer.encode(code, add_special_tokens=False)
        if len(tokens) != 1 or tokens[0] in seen:
            continue
        if tokenizer.encode(prefix + code, add_special_tokens=False) != prefix_ids + tokens:
            continue
        row = len(seen)
        if codes[row] != code or ids[row] != tokens[0]:
            raise ValueError(
                f"D3 decision_config.json disagrees with tokenizer at row {row}, expected {code} / {tokens[0]}"
            )
        seen.add(tokens[0])
        if len(seen) == NUM_ANSWER_CODES:
            return
    raise ValueError(f"Tokenizer yielded {len(seen)} D3 answer codes, expected {NUM_ANSWER_CODES}")


def validate_tokenizer_files(model_dir: str) -> None:
    root = Path(model_dir)
    for name in (*_REQUIRED_FILES, "preprocessor_config.json"):
        if not (root / name).is_file():
            raise FileNotFoundError(f"D3 runtime package requires {name}")
    if not (root / "chat_template.jinja").is_file():
        tokenizer = json.loads((root / "tokenizer_config.json").read_text(encoding="utf-8"))
        if not tokenizer.get("chat_template"):
            raise ValueError("D3 requires chat_template.jinja or a tokenizer chat template")
    validate_decision_config(root)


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
