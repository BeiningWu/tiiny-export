"""Check the request used for Craft stage reuse without loading model weights."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import pytest

from tiiny_export.exporters import registry
from tiiny_export.exporters.common.craft.build import craft_request


def _exporter(model_type: str, root: Path):
    return registry.create_exporter(
        model_type, project_root=str(root.parent), work_dir="work", output_dir="out", model_dir=str(root)
    )


def _requests(exporter):
    return {
        spec.name: craft_request(exporter, spec) for spec in exporter._build_component_specs() if spec.kind == "craft"
    }


@pytest.mark.parametrize(
    ("model_type", "files", "affected"),
    [
        ("funasr_nano", ["config.yaml", "Qwen3-0.6B/config.json"], {"model.pt": {"audio_encoder", "llm"}}),
        ("funasr_nano_mlt", ["config.yaml", "Qwen3-0.6B/config.json"], {"model.pt": {"audio_encoder", "llm"}}),
        ("parakeet_tdt_0.6b_v3", [], {"custom.nemo": {"encoder", "decoder_joint"}}),
        (
            "cosyvoice3_0.5b_rl",
            ["CosyVoice-BlankEN/config.json"],
            {"llm.rl.pt": {"language"}, "flow.pt": {"flow"}, "hift.pt": {"hift"}},
        ),
        (
            "voxcpm2",
            ["config.json", "model.safetensors"],
            {"audiovae.pth": {"audio_vae_encoder", "audio_vae_decoder"}},
        ),
    ],
)
def test_weight_changes_invalidate_only_consumers(tmp_path, model_type, files, affected):
    for filename in [*files, *affected]:
        path = tmp_path / filename
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"{}")
    exporter = _exporter(model_type, tmp_path)
    before = _requests(exporter)
    (tmp_path / "unrelated.bin").touch()
    assert _requests(exporter) == before

    for filename, consumers in affected.items():
        path = tmp_path / filename
        stamp = path.stat().st_mtime_ns
        path.write_bytes(b"42")
        os.utime(path, ns=(stamp, stamp + 2_000_000_000))
        after = _requests(exporter)
        assert {name for name in before if before[name] != after[name]} == consumers
        for name in consumers:
            assert after[name]["checkpoint_files"][filename] == [2, path.stat().st_mtime_ns]
        before = after


def test_voxcpm2_prefers_safetensors_over_pth(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "audiovae.safetensors").touch()
    exporter = _exporter("voxcpm2", tmp_path)
    before = _requests(exporter)
    (tmp_path / "audiovae.pth").touch()
    assert _requests(exporter) == before
    (tmp_path / "audiovae.safetensors").unlink()
    assert _requests(exporter)["audio_vae_encoder"]["checkpoint_files"] == {
        "audiovae.pth": [0, (tmp_path / "audiovae.pth").stat().st_mtime_ns]
    }


def test_parakeet_resolves_one_archive_only_at_request_time(tmp_path):
    exporter = _exporter("parakeet_tdt_0.6b_v3", tmp_path)
    assert exporter._build_stages()
    with pytest.raises(FileNotFoundError, match="No .nemo archive"):
        _requests(exporter)
    for name in ("a.nemo", "b.nemo"):
        (tmp_path / name).touch()
    with pytest.raises(RuntimeError, match="Multiple .nemo archives"):
        _requests(exporter)


def test_parakeet_direct_archive(tmp_path):
    archive = tmp_path / "model.nemo"
    archive.touch()
    exporter = _exporter("parakeet_tdt_0.6b_v3", archive)
    for request in _requests(exporter).values():
        assert request["checkpoint_files"] == {"model.nemo": [0, archive.stat().st_mtime_ns]}


def test_external_checkpoint_still_required(tmp_path, monkeypatch):
    root = tmp_path / "model"
    root.mkdir()
    archive = tmp_path / "outside.bin"
    exporter = _exporter("parakeet_tdt_0.6b_v3", root)
    groups = [replace(group, checkpoint_files=(str(archive),)) for group in exporter._build_craft_groups()]
    monkeypatch.setattr(exporter, "_build_craft_groups", lambda: groups)
    with pytest.raises(FileNotFoundError, match="outside.bin"):
        _requests(exporter)
    archive.touch()
    assert str(archive) in _requests(exporter)["encoder"]["checkpoint_files"]
