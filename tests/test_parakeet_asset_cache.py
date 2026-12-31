"""Exercise NeMo extraction and conversion without importing or stubbing the Craft SDK."""

from __future__ import annotations

import io
import os
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from tiiny_export.exporters.asr.parakeet_tdt import assets


EMBED = "decoder.prediction.embed.weight"


@pytest.fixture(autouse=True)
def private_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))


def _archive(directory: Path, value: float, mtime: int) -> Path:
    directory.mkdir(exist_ok=True)
    archive = directory / "model.nemo"
    payload = io.BytesIO()
    torch.save({EMBED: torch.full((2, 2), value)}, payload)
    with tarfile.open(archive, "w:gz") as tar:
        for name, data in (
            ("model_weights.ckpt", payload.getvalue()),
            ("x_tokenizer.model", f"spm{value}".encode()),
            ("x_vocab.txt", f"vocab{value}".encode()),
            ("x_tokenizer.vocab", f"spe_vocab{value}".encode()),
        ):
            info = tarfile.TarInfo(f"./nested/{name}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    os.utime(archive, (mtime, mtime))
    return archive


def test_archive_switch_and_in_place_replacement(tmp_path):
    target = tmp_path / "craft" / "model.safetensors"
    converted = []
    for folder, value, mtime in (("a", 1.0, 3000), ("b", 2.0, 2000), ("a", 3.0, 1000)):
        archive = _archive(tmp_path / folder, value, mtime)
        assert assets.extract_embedding(str(archive.parent))[0, 0].item() == value
        vocab = assets.extract_vocab_assets(str(archive), str(tmp_path / "out"))
        assert set(vocab) == {"spm", "vocab", "spe_vocab"}
        for role, path in vocab.items():
            assert Path(path).read_text() == f"{role}{value}"
        converted.append(assets.ensure_safetensors_from_nemo(archive, target))
    assert [load_file(path)[EMBED][0, 0].item() for path in converted] == [1.0, 2.0, 3.0]


def test_cache_hit_avoids_reopening_archive(tmp_path, monkeypatch):
    archive = _archive(tmp_path, 1.0, 1000)
    target = tmp_path / "craft" / "model.safetensors"
    checkpoint = assets.extract_checkpoint(str(archive))
    monkeypatch.setattr(tarfile, "open", lambda *a, **kw: pytest.fail("reopened cached archive"))
    converted = assets.ensure_safetensors_from_nemo(archive, target)
    monkeypatch.setattr(assets, "save_file", lambda *a, **kw: pytest.fail("rewrote cached conversion"))
    assert assets.extract_checkpoint(str(tmp_path)) == checkpoint
    assert assets.ensure_safetensors_from_nemo(archive, target) == converted


def test_cached_checkpoint_requires_source_archive(tmp_path):
    archive = _archive(tmp_path, 1.0, 1000)
    assets.extract_checkpoint(str(tmp_path))
    archive.unlink()
    with pytest.raises(FileNotFoundError, match="No .nemo archive"):
        assets.extract_checkpoint(str(tmp_path))


@pytest.mark.parametrize("step", ["extract", "convert"])
def test_interrupted_write_is_retried(tmp_path, monkeypatch, step):
    archive = _archive(tmp_path, 2.0, 1000)
    target = tmp_path / "craft" / "model.safetensors"

    def interrupt(source, destination):
        if step == "extract":
            destination.write(b"partial")
        else:
            Path(destination).write_bytes(b"partial")
        raise OSError("interrupted")

    with monkeypatch.context() as patch:
        if step == "extract":
            patch.setattr(assets.shutil, "copyfileobj", interrupt)
        else:
            patch.setattr(assets, "save_file", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            assets.ensure_safetensors_from_nemo(archive, target)
    result = assets.ensure_safetensors_from_nemo(archive, target)
    assert load_file(result)[EMBED][0, 0].item() == 2.0


def test_concurrent_conversions_share_complete_files(tmp_path):
    archive = _archive(tmp_path, 3.0, 1000)
    target = tmp_path / "craft" / "model.safetensors"
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(assets.ensure_safetensors_from_nemo, archive, target) for _ in range(4)]
    results = {future.result() for future in futures}
    assert len(results) == 1
    assert load_file(results.pop())[EMBED][0, 0].item() == 3.0
