"""Integrity and private ABI of source-built Q384 window archives, separate from graph bundles."""

import hashlib
import json
import os
from pathlib import Path
from typing import Literal, NamedTuple

from ....xh2.bundle import sha
from ..profile import MAX_CAPACITY, Q384_PROFILE, validate_geometry


Kind = Literal["base", "blocks", "callbacks"]


_ABI = "xh2.q384-q128.kv1024.v5"


class Layout(NamedTuple):
    capacity: int = Q384_PROFILE.capacity


def _manifest(kind: Kind, layout: Layout, digest: str) -> dict:
    validate_geometry(8, layout.capacity, max_capacity=MAX_CAPACITY)
    # Bind the private slot layout to the binary. This detects corruption, not an untrusted publisher.
    fields = dict(abi=_ABI, kind=kind, sha256=digest, capacity=layout.capacity)
    checksum = hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()
    return dict(**fields, checksum=checksum)


def publish(
    source: Path,
    destination: Path,
    kind: Kind,
    *,
    capacity: int = Q384_PROFILE.capacity,
) -> None:
    """Publish from a private temporary directory on the destination filesystem, without overwriting."""
    metadata = source.with_name(source.name + ".json")
    metadata.write_text(json.dumps(_manifest(kind, Layout(capacity), sha(source)), indent=2) + "\n")
    sidecar = destination.with_name(destination.name + ".json")
    os.link(source, destination)
    try:
        os.link(metadata, sidecar)
    except OSError:
        destination.unlink()
        raise


def read_layout(archive: Path, kind: Kind) -> Layout:
    """Validate the binary and return its geometry requirements."""
    sidecar = archive.with_name(archive.name + ".json")
    try:
        data = json.loads(sidecar.read_bytes())
    except FileNotFoundError as exc:
        raise ValueError(f"Missing metadata for {archive.name} archive. Rebuild the Q384 block library.") from exc
    if not isinstance(data, dict) or type(data.get("capacity")) is not int:
        raise ValueError(f"Invalid Q384 {kind} ABI or checksum in {sidecar}")
    layout = Layout(data["capacity"])
    if data != _manifest(kind, layout, sha(archive)):
        raise ValueError(f"Invalid Q384 {kind} ABI or checksum in {sidecar}")
    return layout
