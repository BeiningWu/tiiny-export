"""On-disk identities shared by the evaluator, the CLI and portable studies."""

import hashlib
import json
import tempfile
from pathlib import Path


def digest(document: object) -> str:
    return hashlib.sha256(json.dumps(document, sort_keys=True, allow_nan=False).encode()).hexdigest()


def publish(path: Path, document: dict) -> None:
    """Readers see a complete document even if the writer is interrupted."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "document"
        staged.write_text(json.dumps(document, sort_keys=True, allow_nan=False, indent=2) + "\n")
        staged.replace(path)


def key(value: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("expected a full content digest")
    return value


def index_record(path: Path, task_id: str | None) -> None:
    """Index before publishing. Readers ignore a marker until the archive has been atomically renamed."""
    if task_id is None:
        return
    archive = path.parent
    index = archive.parent / "index" / archive.name
    folder = index / key(task_id)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / key(path.name)).touch(exist_ok=True)
    if not archive.exists():
        (index / ".ready").touch()


def task_entries(archive: Path, task_id: str) -> list[str]:
    """Rebuild missing indexes from legacy metadata once. Every result still needs identity verification."""
    if not archive.is_dir():
        return []
    index = archive.parent / "index" / archive.name
    ready = index / ".ready"
    if not ready.is_file():
        name = {"trials": "trial.json", "benchmarks": "experiment.json"}[archive.name]
        for path in archive.glob(f"*/{name}"):
            index_record(path.parent, json.loads(path.read_bytes()).get("task_id"))
        index.mkdir(exist_ok=True, parents=True)
        ready.touch()
    return sorted(key(path.name) for path in (index / key(task_id)).glob("*") if (archive / path.name).is_dir())
