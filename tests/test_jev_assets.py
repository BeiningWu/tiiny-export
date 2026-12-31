"""Regression tests for JEV runtime assets and decision readout order."""

import json
import string
from pathlib import Path

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast

from tiiny_export.exporters.jev.d3 import assets as d3
from tiiny_export.exporters.jev.d3.exporter import D3Exporter
from tiiny_export.exporters.jev.d3.specs import MODELS
from tiiny_export.exporters.jev.knowline_qwen3_5.assets import copy_runtime_assets


def test_knowline_repackage_removes_stale_overrides(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    for name in ("tokenizer.json", "preprocessor_config.json"):
        (source / name).write_text("{}")
    (source / "tokenizer_config.json").write_text('{"chat_template":"embedded"}')
    template = source / "chat_template.jinja"
    temperatures = source / "temperatures.json"
    template.write_text("standalone")
    temperatures.write_text('{"score":2}')
    target = tmp_path / "pack"
    copy_runtime_assets(model_dir=str(source), output_dir=str(tmp_path), model_name="pack")
    assert (target / template.name).read_text() == "standalone"
    assert (target / temperatures.name).read_text() == '{"score":2}'

    template.unlink()
    temperatures.unlink()
    copy_runtime_assets(model_dir=str(source), output_dir=str(tmp_path), model_name="pack")
    assert not (target / template.name).exists()
    assert not (target / temperatures.name).exists()
    assert json.loads((target / "tokenizer_config.json").read_text())["chat_template"] == "embedded"


@pytest.fixture
def d3_checkpoint(tmp_path: Path) -> Path:
    root = tmp_path / "d3"
    root.mkdir()
    letters = string.ascii_uppercase
    codes = (list(letters) + [a + b for a in letters for b in letters])[:255]
    vocab = {code: i for i, code in enumerate(codes)}
    backend = Tokenizer(WordLevel({**vocab, "assistant": 255}))
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, chat_template="{{ 'assistant ' }}")
    tokenizer.save_pretrained(root)
    (root / "config.json").write_text("{}")
    (root / "preprocessor_config.json").write_text('{"size":{}}')
    decision = {
        "format_version": 1,
        "format_id": "d3-code-readout-v1",
        "attention_mode": "noncausal_full_attention",
        "pooling": "last",
        "codes": codes,
        "token_ids": list(vocab.values()),
    }
    (root / "decision_config.json").write_text(json.dumps(decision))
    return root


def test_d3_valid_codebook(d3_checkpoint: Path) -> None:
    d3.validate_tokenizer_files(str(d3_checkpoint))


@pytest.mark.parametrize("field", ["codes", "token_ids"])
@pytest.mark.parametrize("change", ["swap", "duplicate", "short"])
def test_d3_rejects_invalid_codebook_before_export_and_copy(d3_checkpoint: Path, field: str, change: str) -> None:
    path = d3_checkpoint / "decision_config.json"
    decision = json.loads(path.read_text())
    values = decision[field]
    if change == "swap":
        values[:2] = values[1::-1]
    elif change == "duplicate":
        values[1] = values[0]
    else:
        values.pop()
    path.write_text(json.dumps(decision))
    root = d3_checkpoint.parent
    exporter = D3Exporter(
        "d3",
        project_root=str(root),
        work_dir=str(root / "work"),
        output_dir=str(root / "out"),
        model_dir=str(d3_checkpoint),
    )
    match = "255 answer codes" if change == "short" else "disagrees with tokenizer"
    with pytest.raises(ValueError, match=match):
        exporter.run_export_pipeline()
    with pytest.raises(ValueError, match=match):
        d3.copy_runtime_assets(model_dir=str(d3_checkpoint), output_dir=str(root), model_name="pack", cfg=MODELS["d3"])
    assert not (root / "pack").exists()
