"""NeMo checkpoint & runtime asset extraction for Parakeet-TDT-0.6B-v3 (no NeMo dependency)."""

from __future__ import annotations

import hashlib
import os
import shutil
import tarfile
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file


CHECKPOINT_SUFFIX = "model_weights.ckpt"
_CACHE_DIRNAME = "tiiny_export_parakeet_tdt"

SPM_SUFFIX = "_tokenizer.model"
VOCAB_SUFFIX = "_vocab.txt"
SPE_VOCAB_SUFFIX = "_tokenizer.vocab"


def resolve_nemo_path(model_dir: str) -> str:
    """Return the ``.nemo`` archive path for a model directory (or the path itself)."""
    if os.path.isfile(model_dir) and model_dir.endswith(".nemo"):
        return os.path.abspath(model_dir)
    if not os.path.isdir(model_dir):
        raise FileNotFoundError(f"Model directory not found: {model_dir}")
    archives = sorted(f for f in os.listdir(model_dir) if f.endswith(".nemo"))
    if not archives:
        raise FileNotFoundError(f"No .nemo archive found in {model_dir}")
    if len(archives) > 1:
        raise RuntimeError(f"Multiple .nemo archives found in {model_dir}: {archives}")
    return os.path.join(os.path.abspath(model_dir), archives[0])


def _archive_key(archive: Path) -> str:
    stat = archive.stat()
    source = f"{archive.resolve()}\0{stat.st_size}\0{stat.st_mtime_ns}"
    return hashlib.sha256(os.fsencode(source)).hexdigest()


def _cache_dir(key: str) -> Path:
    root = Path(tempfile.gettempdir()) / f"{_CACHE_DIRNAME}-{os.getuid()}"
    root.mkdir(mode=0o700, exist_ok=True)
    stat = root.lstat()
    if root.is_symlink() or stat.st_uid != os.getuid() or stat.st_mode & 0o077:
        raise PermissionError(f"Expected a private Parakeet cache directory: {root}")
    cache = root / key
    cache.mkdir(exist_ok=True)
    return cache


def _extract_member(tar: tarfile.TarFile, member: tarfile.TarInfo, target: Path) -> None:
    # Concurrent workers may populate the same entry. Publish only complete files.
    with tempfile.TemporaryDirectory(dir=target.parent) as staging:
        temp = Path(staging) / target.name
        with tar.extractfile(member) as source, temp.open("wb") as output:
            shutil.copyfileobj(source, output)
        temp.replace(target)


def _cached_checkpoint(archive: Path, key: str) -> Path:
    cached = _cache_dir(key) / CHECKPOINT_SUFFIX
    if not cached.is_file():
        with tarfile.open(archive) as tar:
            member = next((m for m in tar if m.isfile() and m.name.endswith(CHECKPOINT_SUFFIX)), None)
            if member is None:
                raise FileNotFoundError(f"{CHECKPOINT_SUFFIX} not found inside {archive}")
            _extract_member(tar, member, cached)
    return cached


def extract_checkpoint(model_dir: str) -> str:
    """Extract the checkpoint once per archive for both runtime assets and Craft."""
    archive = Path(resolve_nemo_path(model_dir))
    return str(_cached_checkpoint(archive, _archive_key(archive)))


def ensure_safetensors_from_nemo(nemo_path: Path, out_sf_path: Path) -> Path:
    """Convert the selected NeMo checkpoint in an archive-specific cache directory."""
    key = _archive_key(nemo_path)
    target = out_sf_path.parent / key / out_sf_path.name
    if target.is_file():
        return target
    checkpoint = torch.load(_cached_checkpoint(nemo_path, key), map_location="cpu", weights_only=True)
    state = checkpoint.get("state_dict", checkpoint.get("model", checkpoint))
    tensors = {k: v.detach().clone().contiguous() for k, v in state.items() if isinstance(v, torch.Tensor)}
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as staging:
        temp = Path(staging) / target.name
        save_file(tensors, temp)
        temp.replace(target)
    return target


def extract_vocab_assets(model_dir: str, target_dir: str) -> dict[str, str]:
    """Return the cached SentencePiece files for the selected archive."""
    archive = Path(resolve_nemo_path(model_dir))
    work = _cache_dir(_archive_key(archive)) / "vocab"
    work.mkdir(exist_ok=True)
    os.makedirs(target_dir, exist_ok=True)

    roles = {"spm": SPM_SUFFIX, "vocab": VOCAB_SUFFIX, "spe_vocab": SPE_VOCAB_SUFFIX}
    out: dict[str, str] = {}
    with tarfile.open(archive) as tar:
        for member in tar:
            if not member.isfile():
                continue
            for role, suffix in roles.items():
                if member.name.endswith(suffix):
                    target = work / Path(member.name).name
                    if not target.is_file():
                        _extract_member(tar, member, target)
                    out[role] = str(target)

    missing = sorted(set(roles) - set(out))
    if missing:
        raise FileNotFoundError(f"Missing tokenizer assets in {archive}: {missing}")
    return out


def load_state_dict(model_dir: str) -> dict[str, torch.Tensor]:
    """Load the raw checkpoint (no NeMo), memory-mapped and on CPU."""
    return torch.load(extract_checkpoint(model_dir), map_location="cpu", mmap=True, weights_only=True)


def split_state_dict(sd: dict[str, torch.Tensor]) -> dict[str, dict[str, torch.Tensor]]:
    """Partition the checkpoint into frontend, encoder, decoder_joint, and embedding tensors."""
    groups: dict[str, dict[str, torch.Tensor]] = {
        "mel": {},
        "encoder": {},
        "decoder_joint": {},
        "embedding": {},
        "tokenizer": {},
    }
    for key, value in sd.items():
        if key.startswith("preprocessor.featurizer."):
            groups["mel"][key[len("preprocessor.featurizer.") :]] = value
        elif key.startswith("encoder."):
            groups["encoder"][key[len("encoder.") :]] = value
        elif key.startswith("joint.enc."):
            groups["encoder"]["joint_enc." + key[len("joint.enc.") :]] = value
        elif key == "decoder.prediction.embed.weight":
            groups["embedding"]["weight"] = value
        elif key.startswith("decoder.prediction.dec_rnn.lstm."):
            groups["decoder_joint"][key[len("decoder.prediction.dec_rnn.") :]] = value
        elif key.startswith("joint."):
            groups["decoder_joint"][key[len("joint.") :]] = value
        else:
            raise KeyError(f"Unmapped checkpoint key: {key}")

    consumed = sum(len(group) for group in groups.values())
    if consumed != len(sd):
        raise RuntimeError(f"Checkpoint split lost tensors: {consumed} of {len(sd)}")
    return groups


def extract_embedding(model_dir: str) -> torch.Tensor:
    """Extract the predictor token embedding weight from the .nemo archive."""
    groups = split_state_dict(load_state_dict(model_dir))
    return groups["embedding"]["weight"].detach().cpu().contiguous()
