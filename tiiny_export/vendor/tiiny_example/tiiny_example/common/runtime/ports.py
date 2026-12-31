from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .kv_cache import VALUE_GROUP, cache_identity, split_cache_inputs


_STATE_RESULT_RE = re.compile(r"^(conv_x|conv_bc|conv|state)_(\d+)$")


def craft_ports_path(hmm_path: str | Path) -> Path | None:
    path = Path(hmm_path)
    stem = path.name.removesuffix("_graph.strip.hmm").removesuffix("_graph.hmm").removesuffix(".hmm")
    candidate = path.parent / "ports" / f"{stem}.json"
    return candidate if candidate.is_file() else None


class PortMap:
    """Logical-to-physical tensor port mapping parsed from Craft ``*.ports.json``."""

    def __init__(self, metadata: Mapping[str, Any]) -> None:
        self.metadata = dict(metadata)
        graph_inputs, cache_inputs = split_cache_inputs(list(metadata.get("graph_inputs") or ()))
        graph_results = list(metadata.get("graph_results") or ())
        self.physical_inputs: tuple[str, ...] = tuple(metadata.get("inputs") or ())
        self.physical_outputs: tuple[str, ...] = tuple(metadata.get("outputs") or ())
        self.cache_layouts: dict[str, dict[str, Any]] = dict(metadata.get("cache_layouts") or ())

        if not graph_inputs and not cache_inputs and self.physical_inputs and "shape" in metadata:
            # tiiny_ir Program/Stage graphs omit graph_inputs and expose one implicit input at arg0.
            self.logical_inputs: tuple[str, ...] = ("hidden",)
            self.input_specs: dict[str, dict[str, Any]] = {
                "hidden": {"shape": list(metadata["shape"]), "dtype": "float16"}
            }
        else:
            self.logical_inputs = tuple(name for name, _ in graph_inputs)
            self.input_specs = {name: dict(spec) for name, spec in graph_inputs}

        if not graph_results and self.physical_outputs:
            self.logical_outputs: tuple[str, ...] = tuple(
                "logits" if idx == 0 else f"output_{idx}" for idx in range(len(self.physical_outputs))
            )
        else:
            self.logical_outputs = tuple(graph_results)

        if len(self.physical_inputs) < len(self.logical_inputs) + len(cache_inputs):
            raise ValueError("ports metadata has fewer physical inputs than graph_inputs")
        if len(self.physical_outputs) < len(self.logical_outputs):
            raise ValueError("ports metadata has fewer physical outputs than graph_results")

        self.input_map: dict[str, str] = dict(zip(self.logical_inputs, self.physical_inputs))
        self.output_map: dict[str, str] = dict(zip(self.logical_outputs, self.physical_outputs))

        cache_ports: list[tuple[str, str, dict[str, Any]]] = []
        shared_input_bindings: dict[str, list[str]] = {}
        state_out_roles = {m.group(1) for out in self.logical_outputs if (m := _STATE_RESULT_RE.match(out)) is not None}
        cursor = len(self.logical_inputs)
        for name, spec in cache_inputs:
            cache_ports.append((name, self.physical_inputs[cursor], dict(spec)))
            cursor += 1
        self.explicit_kv = bool(cache_inputs)
        self.rollback_alignment = VALUE_GROUP if any(name == "v_tail_0" for name, _ in cache_inputs) else 1
        top_layer_ports = metadata.get("layer_ports") or ()
        top_layer_width = metadata.get("layer_width")
        top_capacity = 0 if top_layer_width == 0 or not top_layer_ports else int(metadata.get("capacity", 0) or 0)
        groups = [
            {
                "capacity": top_capacity,
                "layer_ports": top_layer_ports,
                "shared_ports": metadata.get("shared_ports") or (),
            },
            *(metadata.get("stages") or ()),
        ]
        for group in groups:
            layer_ports = list(group.get("layer_ports") or ())
            shared_ports = list(group.get("shared_ports") or ())
            capacity = int(group.get("capacity", 0) or 0)
            required = capacity * len(layer_ports) + len(shared_ports)
            if capacity < 0 or cursor + required > len(self.physical_inputs):
                raise ValueError("Missing physical ports for declared layer or shared inputs")
            for _ in range(capacity if layer_ports else 0):
                for logical_name, spec in layer_ports:
                    cache_ports.append((str(logical_name), self.physical_inputs[cursor], dict(spec)))
                    cursor += 1
            for logical_name, spec in shared_ports:
                phys_name = self.physical_inputs[cursor]
                name_str = str(logical_name)
                spec_dict = dict(spec)
                is_state_cache = (
                    phys_name in self.cache_layouts
                    or spec_dict.get("role") is not None
                    or name_str in state_out_roles
                    or name_str.removesuffix("_state") in state_out_roles
                )
                if is_state_cache:
                    cache_ports.append((name_str, phys_name, spec_dict))
                else:
                    shared_input_bindings.setdefault(name_str, []).append(phys_name)
                cursor += 1

        # A native attention stage may repeat the same length and mask arguments per layer.
        # Only K/V persist and may be bound to the decode HMM.
        self.request_copies: dict[str, tuple[str, ...]] = {}
        roles = {role for role, _, _ in cache_ports}
        native_kv = {"key", "value", "valid", "current"}
        if self.logical_inputs == ("hidden",) and roles - {"attention_mask"} == native_kv:
            for name in ("valid", "current", "attention_mask"):
                copies = [(phys, spec) for role, phys, spec in cache_ports if role == name]
                if copies:
                    if any(
                        spec.get(field) != copies[0][1].get(field)
                        for _, spec in copies
                        for field in ("shape", "dtype", "packing")
                    ):
                        raise ValueError(f"Conflicting request inputs for {name}")
                    self.logical_inputs += (name,)
                    self.input_map[name], self.input_specs[name] = copies[0]
                    phys_list = tuple(phys for phys, _ in copies)
                    self.request_copies[name] = phys_list
                    shared_input_bindings[name] = list(phys_list)
            cache_ports = [port for port in cache_ports if port[0] not in self.request_copies]

        self.cache_ports: tuple[tuple[str, str, dict[str, Any]], ...] = tuple(cache_ports)
        self.shared_input_map: dict[str, tuple[str, ...]] = {k: tuple(v) for k, v in shared_input_bindings.items()}
        self.shared_input_names: tuple[str, ...] = tuple(shared_input_bindings.keys())
        self.positional_inputs: tuple[str, ...] = self.logical_inputs + tuple(
            n for n in self.shared_input_names if n not in self.input_map
        )
        for name, phys_tuple in self.shared_input_map.items():
            self.input_map.setdefault(name, phys_tuple[0])
        self.scratch_ports: tuple[str, ...] = tuple(self.physical_inputs[cursor:])
        self.state_output_pairs: tuple[tuple[str, str], ...] = self._pair_state_outputs()

    def _pair_state_outputs(self) -> tuple[tuple[str, str], ...]:
        """Pair logical state results (e.g. ``conv_0``, ``state_0``) with input cache ports."""
        by_role: dict[str, list[str]] = {}
        for role, phys_name, _ in self.cache_ports:
            by_role.setdefault(role, []).append(phys_name)

        role_cursors: dict[str, int] = {}
        pairs: list[tuple[str, str]] = []
        for logical_out in self.logical_outputs:
            match = _STATE_RESULT_RE.match(logical_out)
            if match is None:
                continue
            role = match.group(1)
            candidates = by_role.get(role) or by_role.get(f"{role}_state") or ()
            idx = role_cursors.get(role, 0)
            if idx < len(candidates):
                pairs.append((candidates[idx], self.output_map[logical_out]))
                role_cursors[role] = idx + 1
        return tuple(pairs)

    @classmethod
    def from_file(cls, path: str | Path) -> "PortMap":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def resolve_input(self, name: str) -> str:
        return self.input_map.get(name, name)

    def resolve_output(self, name: str) -> str:
        return self.output_map.get(name, name)

    def cache_bindings(self, other: PortMap) -> list[tuple[str, str]]:
        """Repeated roles follow layer order within each role, independent of K/V interleaving."""
        if self.rollback_alignment != other.rollback_alignment:
            raise ValueError("Cannot share KV caches with different value tail contracts")
        if any(ports.explicit_kv or ports.request_copies for ports in (self, other)):
            if len(self.cache_ports) != len(other.cache_ports):
                raise ValueError("Cannot bind Craft sessions with different cache port counts")
            bindings = []
            for index, ((src_role, src_name, src_spec), (dst_role, dst_name, dst_spec)) in enumerate(
                zip(self.cache_ports, other.cache_ports, strict=True)
            ):
                if cache_identity(src_role, index) != cache_identity(dst_role, index):
                    raise ValueError(f"Incompatible KV cache roles {src_role} and {dst_role}")
                if tuple(src_spec["shape"]) != tuple(dst_spec["shape"]) or src_spec["dtype"] != dst_spec["dtype"]:
                    raise ValueError(f"Incompatible KV cache buffers {src_role} and {dst_role}")
                if self.cache_layouts.get(src_name) != other.cache_layouts.get(dst_name):
                    raise ValueError(f"Incompatible KV cache layouts for {src_role} and {dst_role}")
                bindings.append((src_name, dst_name))
            return bindings

        def indexed(ports):
            counts = {}
            result = {}
            for role, name, spec in ports:
                index = counts.get(role, 0)
                counts[role] = index + 1
                result[role, index] = (name, spec)
            return result

        src, dst = indexed(self.cache_ports), indexed(other.cache_ports)
        if src.keys() != dst.keys():
            raise ValueError(f"Incompatible cache roles: {src.keys() ^ dst.keys()}")
        bindings = []
        for key, (name, spec) in src.items():
            target, target_spec = dst[key]
            for field in ("role", "layer", "layer_id", "layer_index", "layout", "dtype", "shape"):
                if field in spec and field in target_spec and spec[field] != target_spec[field]:
                    raise ValueError(f"Incompatible {field} for cache {key}")
            source_layout = self.cache_layouts.get(name, {})
            target_layout = other.cache_layouts.get(target, {})
            for field in ("shape", "dtype", "strides", "format", "mem_size"):
                if field in source_layout and field in target_layout and source_layout[field] != target_layout[field]:
                    raise ValueError(f"Incompatible cache layout {field} for {key}")
            bindings.append((name, target))
        return bindings
