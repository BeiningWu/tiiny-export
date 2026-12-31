"""Repackaging from another checkpoint must not keep the previous checkpoint's host assets."""

from __future__ import annotations

import json
import os
import sys
import types
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from tiiny_export.exporters.tts.vibevoice import assets as base_assets
from tiiny_export.exporters.tts.vibevoice.exporter import VibeVoiceExporter
from tiiny_export.exporters.tts.vibevoice.realtime import assets as realtime_assets
from tiiny_export.exporters.tts.vibevoice.realtime.exporter import VibeVoiceRealtimeExporter
from tiiny_export.exporters.tts.vibevoice.realtime.specs import HIDDEN_SIZE, LANGUAGE_LAYERS


class _Tokenizer:
    def add_special_tokens(self, tokens):
        pass

    def convert_tokens_to_ids(self, token):
        return 1

    def save_pretrained(self, target):
        target.mkdir(parents=True, exist_ok=True)
        (target / "tokenizer.json").write_text("{}")


AUTO_TOKENIZER = SimpleNamespace(from_pretrained=lambda *args, **kwargs: _Tokenizer())
EMBED = "model.language_model.embed_tokens.weight"


def _write_json(path, document):
    path.write_text(json.dumps(document))


def test_vibevoice_repackage_refreshes_embeddings(tmp_path, monkeypatch):
    monkeypatch.setattr(base_assets, "AutoTokenizer", AUTO_TOKENIZER)
    package = tmp_path / "package"
    head = dict(ddpm_num_steps=1000, ddpm_beta_schedule="cosine", prediction_type="v", ddpm_num_inference_steps=5)
    for value in (1.0, 2.0):
        model = tmp_path / f"model{value}"
        model.mkdir()
        _write_json(model / "config.json", {"diffusion_head_config": head, "decoder_config": {"vocab_size": 8}})
        _write_json(model / "preprocessor_config.json", {"language_model_pretrained_name": "unused"})
        tensors = {
            EMBED: torch.full((2, 2), value),
            "model.speech_scaling_factor": torch.tensor(value),
            "model.speech_bias_factor": torch.tensor(value),
        }
        save_file(tensors, model / "model.safetensors")
        _write_json(model / "model.safetensors.index.json", {"weight_map": dict.fromkeys(tensors, "model.safetensors")})

        exporter = SimpleNamespace(model_dir=str(model), hmm_target_dir=str(package))
        VibeVoiceExporter._copy_model_assets(exporter)

        assert load_file(package / "embeddings.safetensors")["weight"][0, 0].item() == value
        normalization = json.loads((package / "metadata/latent_normalization.json").read_text())
        assert normalization == {"speech_scaling_factor": value, "speech_bias_factor": value}
        assert (package / "tokenizer/tokenizer.json").read_text() == "{}"
        if value == 1.0:
            (package / "tokenizer/tokenizer.json").write_text("old")


@pytest.fixture
def fake_voice_runtime(monkeypatch):
    """Stand in for the SDK packing and the pickled prompt; the voice conversion itself is real."""
    bfp = types.ModuleType("tcim.test_utils.bfp")
    bfp.cast_fp_data_to_act_hmfp_data = lambda value, *args, out_dtype: value.astype(out_dtype)
    for name in ("tcim", "tcim.test_utils"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, bfp.__name__, bfp)

    def load_prompt(source, **kwargs):
        value = float(source.read_text())
        prompt = {}
        for name, layers in (
            ("lm", LANGUAGE_LAYERS["text_model"]),
            ("tts_lm", LANGUAGE_LAYERS["tts_model"]),
            ("neg_tts_lm", LANGUAGE_LAYERS["tts_model"]),
        ):
            tensors = [torch.full((1, 2, 1, 64), value)] * layers
            cache = SimpleNamespace(key_cache=tensors, value_cache=tensors)
            prompt[name] = {"past_key_values": cache}
        prompt["neg_tts_lm"]["last_hidden_state"] = torch.full((1, 1, HIDDEN_SIZE), value)
        return prompt

    monkeypatch.setattr(realtime_assets.torch, "load", load_prompt)


def test_realtime_repackage_refreshes_embeddings_and_voices(tmp_path, monkeypatch, fake_voice_runtime):
    monkeypatch.setattr(realtime_assets, "AutoTokenizer", AUTO_TOKENIZER)
    package = tmp_path / "package"
    # The second checkpoint's voice prompt is older than the first conversion.
    for value, mtime in ((1.0, None), (2.0, 1_000_000)):
        model = tmp_path / f"model{value}"
        (model / "voices").mkdir(parents=True)
        (model / "voices" / "speaker.pt").write_text(str(value))
        if mtime is not None:
            os.utime(model / "voices" / "speaker.pt", (mtime, mtime))
        _write_json(model / "config.json", {})
        _write_json(model / "preprocessor_config.json", {"language_model_pretrained_name": "unused"})
        save_file(
            {
                EMBED: torch.full((2, 2), value),
                "model.tts_input_types.weight": torch.zeros(2, 2),
                "model.speech_scaling_factor": torch.tensor(value),
                "model.speech_bias_factor": torch.tensor(value),
            },
            model / "model.safetensors",
        )

        exporter = SimpleNamespace(
            model_dir=str(model),
            hmm_target_dir=str(package),
            artifact_registry=SimpleNamespace(get_craft_component=lambda name: None),
        )
        VibeVoiceRealtimeExporter._copy_model_assets(exporter)

        assert load_file(package / "embeddings.safetensors")["weight"][0, 0].item() == value
        assert load_file(package / "voices" / "speaker.safetensors")["negative_hidden"][0, 0, 0].item() == value
        normalization = json.loads((package / "latent_normalization.json").read_text())
        assert normalization == {"speech_scaling_factor": value, "speech_bias_factor": value}
        assert (package / "tokenizer/tokenizer.json").read_text() == "{}"
        if value == 1.0:
            (package / "tokenizer/tokenizer.json").write_text("old")


def test_tokenizer_refresh_clears_stale_overrides(tmp_path):
    target = tmp_path / "tokenizer"
    target.mkdir()
    (target / "chat_template.jinja").write_text("old")
    (target / "added_tokens.json").write_text("{}")
    (target / "notes.txt").write_text("keep")
    base_assets.save_tokenizer(_Tokenizer(), target)
    assert not (target / "chat_template.jinja").exists()
    assert not (target / "added_tokens.json").exists()
    assert (target / "notes.txt").read_text() == "keep"


def test_voice_removal_and_rename_refresh_default(tmp_path, fake_voice_runtime):
    source = tmp_path / "model"
    voices = source / "voices"
    voices.mkdir(parents=True)
    package = tmp_path / "package"
    (package / "metadata").mkdir(parents=True)
    _write_json(package / "metadata/acoustic_decoder.json", {"state_shapes": [[1, 1, 1]]})
    (package / "tokenizer").mkdir()
    for filename in ("embeddings.safetensors", "tokenizer/tokenizer.json", "latent_normalization.json", "dummy.hmm"):
        (package / filename).touch()
    registry = SimpleNamespace(get_hmm=lambda *args: "dummy.hmm", get_weight_manifests=lambda names: {})
    exporter = SimpleNamespace(model_dir=str(source), hmm_target_dir=str(package))

    carter = voices / "en-Carter_man.pt"
    carter.write_text("1")
    (voices / "Alice.pt").write_text("2")
    (voices / "Bob.pt").write_text("3")
    realtime_assets.export_voices(source, package, text_key_target=None)
    config = VibeVoiceRealtimeExporter._build_config(exporter, registry)
    assert config["default_voice"] == "en-Carter_man"

    unrelated = package / "voices/00-extra.safetensors"
    save_file({"other": torch.ones(1)}, unrelated)
    carter.unlink()
    (voices / "Alice.pt").rename(voices / "Zoe.pt")
    realtime_assets.export_voices(source, package, text_key_target=None)
    config = VibeVoiceRealtimeExporter._build_config(exporter, registry)
    assert config["voices"] == {"Bob": "voices/Bob.safetensors", "Zoe": "voices/Zoe.safetensors"}
    assert config["default_voice"] == "Bob"
    assert not (package / "voices/en-Carter_man.safetensors").exists()
    assert not (package / "voices/Alice.safetensors").exists()
    assert unrelated.is_file()


def test_voice_cache_checks_content_and_reuses_identical_prompt(tmp_path, monkeypatch, fake_voice_runtime):
    source = tmp_path / "source"
    package = tmp_path / "package"
    (source / "voices").mkdir(parents=True)
    prompt = source / "voices/speaker.pt"
    for value in (1, 2):
        prompt.write_text(str(value))
        os.utime(prompt, (1000, 1000))
        realtime_assets.export_voices(source, package, text_key_target=None)
        converted = load_file(package / "voices/speaker.safetensors")
        assert converted["negative_hidden"][0, 0, 0].item() == value

    def unexpected_conversion(*args, **kwargs):
        pytest.fail("unchanged prompt was converted again")

    monkeypatch.setattr(realtime_assets, "export_voice", unexpected_conversion)
    prompt.touch()
    realtime_assets.export_voices(source, package, text_key_target=None)


def test_voice_metadata_tracks_actual_key_scales(tmp_path):
    prompt = tmp_path / "speaker.pt"
    prompt.write_text("1")
    scales = torch.ones(4, 2, 64)
    first = realtime_assets._voice_metadata(prompt, scales)
    assert first == realtime_assets._voice_metadata(prompt, scales.clone())
    assert first != realtime_assets._voice_metadata(prompt, scales * 2)
    assert first != realtime_assets._voice_metadata(prompt, None)


def test_failed_prompt_conversion_keeps_previous_voice_set(tmp_path, fake_voice_runtime):
    source = tmp_path / "source"
    package = tmp_path / "package"
    voices = source / "voices"
    voices.mkdir(parents=True)
    (voices / "a.pt").write_text("1")
    (voices / "b.pt").write_text("2")
    realtime_assets.export_voices(source, package, text_key_target=None)
    (voices / "a.pt").write_text("3")
    (voices / "b.pt").unlink()
    (voices / "c.pt").write_text("invalid")
    with pytest.raises(ValueError, match="invalid"):
        realtime_assets.export_voices(source, package, text_key_target=None)
    assert load_file(package / "voices/a.safetensors")["negative_hidden"][0, 0, 0].item() == 1
    assert (package / "voices/b.safetensors").is_file()
    assert not (package / "voices/c.safetensors").exists()
