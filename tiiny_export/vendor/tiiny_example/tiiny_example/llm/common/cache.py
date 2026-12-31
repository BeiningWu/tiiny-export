"""Load the standard attention prefill/decode pair with one set of KV buffers."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from tiiny_example.common.runtime.craft import CraftSession
from tiiny_example.common.runtime.resources import SessionOwner


def load_attention_pair(
    owner: SessionOwner, root: Path, config: Mapping[str, Any]
) -> tuple[CraftSession, CraftSession]:
    prefill_ports = config.get("prefill_ports_path")
    decode_ports = config.get("decode_ports_path")
    if config.get("kv_cache_rollback_alignment", 1) != 1 and not (prefill_ports and decode_ports):
        raise ValueError("Packed KV cache rollback requires both Craft port descriptors")
    prefill = owner.open_session(root / config["prefill_path"], ports_path=root / prefill_ports)
    if config.get("kv_cache_rollback_alignment", 1) != prefill.port_map.rollback_alignment:
        raise ValueError("Configured KV rollback alignment disagrees with the Craft cache ports")
    decode = owner.open_session(
        root / config["decode_path"], ports_path=root / decode_ports, dummy_all_caches=True
    )
    prefill.bind_shared_caches(decode)
    return prefill, decode
