"""Legacy Linear packer imports and adapter for Tiiny IR weight packages."""

import hashlib
import json
from pathlib import Path

from ...xh2.packing.linear_weights import ZERO_PAGE_BYTES, macro_map, pack_macros, pack_weights, weight_bytes


__all__ = ["ZERO_PAGE_BYTES", "macro_map", "pack_from_package", "pack_macros", "pack_weights", "weight_bytes"]


def pack_from_package(directory: str | Path, parameter: str, *, graph: str | None = None):
    """Pack one two-core, output-sharded SSFP8 Linear from a trusted Tiiny IR weight package."""
    import numpy as np

    root = Path(directory).resolve()
    index = json.loads((root / "weights.bin.json").read_text())
    if index.get("format_version") != 1:
        raise ValueError("unknown weight package format")
    graphs = [item for item in index["graphs"] if graph is None or item["file"] == graph]
    if len(graphs) != 1:
        raise ValueError("select a single source graph by HMM filename")
    data = (root / index["binary_file"]).resolve()
    if not data.is_relative_to(root) or data.stat().st_size != index["binary_size"]:
        raise ValueError("weight package location or size mismatch")
    entries = {v["hash"]: v for v in index["weights"]}
    if len(entries) != len(index["weights"]):
        raise ValueError("duplicate weight package hash")
    known = {key for sub in graphs[0]["sub_models"] for key in sub["weight_hashes"]}
    bindings = [
        item
        for item in graphs[0]["parameter_bindings"]
        if any(src["parameter"] == parameter for src in item["sources"])
    ]
    if len(bindings) != 6 or any(len(b["sources"]) != 1 for b in bindings):
        raise ValueError("expected six projection planes, one source per plane")
    bindings.sort(key=lambda item: item["table_slot"])
    slots = [b["table_slot"] for b in bindings]
    if any(type(i) is not int or i < 0 for i in slots) or slots != list(range(slots[0], slots[0] + 6)):
        raise ValueError("expected consecutive projection table slots")
    out_features, depth = bindings[0]["sources"][0]["parameter_shape"]
    if any(type(n) is not int or n <= 0 for n in (out_features, depth)) or out_features % 512 or depth % 64:
        raise ValueError("projection has unaligned dimensions")
    columns = out_features // 2
    size = columns * depth
    cores = []
    for i in (0, 3):
        arrays = {}
        for binding, expected in zip(bindings[i : i + 3], (size, size // 64, size // 32), strict=True):
            src = binding["sources"][0]
            key = binding["weight_hash"]
            if key not in entries or key not in known:
                raise ValueError("unbound projection weight")
            entry = entries[key]
            offset, length = entry["offset"], entry["size"]
            if (
                src["representation"] != "ssfp_linear"
                or src["bits"] != 8
                or src["parameter_shape"] != [out_features, depth]
                or type(length) is not int
                or length != expected
                or type(offset) is not int
                or offset < 0
                or offset + length > index["binary_size"]
                or offset % 64
            ):
                raise ValueError("invalid output-sharded SSFP8 weight plane")
            mantissa = length == size
            if (
                src["part"] != ("mantissa" if mantissa else "scale")
                or src["shape"] != [depth // 64, 64 if mantissa else 1, out_features]
                or src["dtype"] != ("int8" if mantissa else "float16")
            ):
                raise ValueError("invalid source plane description")
            arrays[length] = np.memmap(data, np.uint8, mode="r", offset=offset, shape=(length,))
            digest = hashlib.sha256(arrays[length]).digest()
            if hex(int.from_bytes(digest[:8], "little")) != key:
                raise ValueError("projection plane checksum mismatch")
        cores.append((arrays[size], arrays[size // 64], arrays[size // 32]))
    return pack_weights(cores, depth, columns)
