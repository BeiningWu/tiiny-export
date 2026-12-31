"""Structured Python-to-C++ config headers, SM region layouts and named slot ABIs."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..recipe import normalize_generated_header_name
from .identifiers import check_cpp_identifier
from .resources import SM_LIMIT as SM_LIMIT_BYTES
from .resources import SmAllocation, SmLayout, sm_sequence


if TYPE_CHECKING:
    from ..spec import KernelSpec, KernelSpecV2


# Preserve the original import path for existing operators and configuration tools.
__all__ = ["ConfigHeader", "MEMSPACE_BASE", "NamedSlots", "SM_LIMIT_BYTES", "SmAllocation", "SmLayout", "sm_sequence"]

MEMSPACE_BASE = 100000


def _pascal_case(name: str) -> str:
    parts = [p for p in name.split("_") if p]
    if not parts:
        raise ValueError(f"Cannot convert {name!r} to a C++ identifier")
    return check_cpp_identifier("".join(p[:1].upper() + p[1:] for p in parts), "field name")


@dataclass(frozen=True)
class NamedSlots:
    """Named slot indices and memspace IDs derived directly from a KernelSpec/KernelSpecV2."""

    entries: tuple[tuple[str, int], ...]

    def __post_init__(self) -> None:
        items = tuple((k, v) for k, v in self.entries)
        seen: set[str] = set()
        for name, idx in items:
            check_cpp_identifier(name, "slot name")
            if name in seen:
                raise ValueError(f"Duplicate slot name: {name!r}")
            if type(idx) is not int or idx < 0:
                raise ValueError(f"Slot index for {name!r} must be a nonnegative integer, got {idx!r}")
            seen.add(name)
        object.__setattr__(self, "entries", items)

    @classmethod
    def from_spec(
        cls,
        spec: KernelSpec | KernelSpecV2,
        *,
        input_names: Sequence[str],
        output_names: Sequence[str],
        weight_names: Mapping[str, str] | None = None,
        workspace_names: Sequence[str] = (),
        scratch_name: str = "Scratch",
    ) -> NamedSlots:
        from ..spec import KernelSpecV2

        is_v2 = isinstance(spec, KernelSpecV2)
        inputs = spec.inputs
        outputs = spec.outputs
        weights = spec.weights if is_v2 else ()
        workspaces = spec.workspaces if is_v2 else ()

        if len(input_names) != len(inputs):
            raise ValueError(f"Expected {len(inputs)} input_names, got {len(input_names)}")
        if len(output_names) != len(outputs):
            raise ValueError(f"Expected {len(outputs)} output_names, got {len(output_names)}")
        if len(workspace_names) != len(workspaces):
            raise ValueError(f"Expected {len(workspace_names)} workspace_names, got {len(workspace_names)}")

        w_map = dict(weight_names or {})
        unknown_w = set(w_map) - {k for k, _ in weights}
        if unknown_w:
            raise ValueError(f"Unknown weight_names keys: {sorted(unknown_w)}")

        entries: list[tuple[str, int]] = []
        for idx, name in enumerate(input_names):
            entries.append((name, idx))
        base = len(inputs)
        for idx, (raw_name, _) in enumerate(weights):
            field = w_map[raw_name] if raw_name in w_map else _pascal_case(raw_name)
            entries.append((field, base + idx))
        base += len(weights)
        for idx, name in enumerate(workspace_names):
            entries.append((name, base + idx))
        entries.append((scratch_name, spec.scratch_slot))
        for idx, name in enumerate(output_names):
            entries.append((name, spec.output_slot + idx))
        return cls(tuple(entries))

    @property
    def items(self) -> tuple[tuple[str, int], ...]:
        return self.entries

    def slot(self, name: str) -> int:
        for key, idx in self.entries:
            if key == name:
                return idx
        raise KeyError(f"Unknown slot name: {name!r}")

    def memspace(self, name: str) -> int:
        return MEMSPACE_BASE + self.slot(name)


@dataclass(frozen=True)
class ConfigHeader:
    """Deterministic generated C++ config header carrying typed constants, SM layout and slots."""

    filename: str
    struct_name: str
    namespace: str | None = None
    role_isolated: bool = False
    includes: tuple[str, ...] = ("<cstdint>",)
    constants: tuple[tuple[str, str, str], ...] = ()
    sm: SmLayout | None = None
    slots: NamedSlots | None = None
    extra_constants: tuple[tuple[str, str, str], ...] = ()
    abi_checks: tuple[str, ...] = ()
    spec: KernelSpec | KernelSpecV2 | None = field(default=None, compare=False, repr=False)

    # In a single-TU entry, qualify weak template instantiations by the archive's entry symbol.
    # Anonymous linkage would also isolate them, but changes HDPL's inlining decisions.
    entry_scoped: bool = False

    @classmethod
    def from_spec(
        cls,
        spec: KernelSpec | KernelSpecV2,
        *,
        filename: str,
        namespace: str,
        sm: SmLayout,
        input_names: Sequence[str],
        output_names: Sequence[str] = ("Output",),
        weight_names: Mapping[str, str] | None = None,
        workspace_names: Sequence[str] = (),
        input_aliases: Mapping[str, str] | None = None,
        struct_name: str = "Config",
        entry_scoped: bool = True,
        includes: tuple[str, ...] = ("<cstdint>",),
        constants: tuple[tuple[str, str, str], ...] = (),
        extra_constants: tuple[tuple[str, str, str], ...] = (),
    ) -> ConfigHeader:
        """Name the physical ports once and derive the matching ABI assertions for the entry."""
        from ..spec import KernelSpecV2

        slots = NamedSlots.from_spec(
            spec,
            input_names=input_names,
            output_names=output_names,
            weight_names=weight_names,
            workspace_names=workspace_names,
        )
        if input_aliases:
            for target in input_aliases.values():
                if target not in input_names:
                    raise ValueError(f"Input alias must refer to a data input, got {target!r}")
            slots = NamedSlots((*slots.items, *((alias, slots.slot(name)) for alias, name in input_aliases.items())))
        first_weight = None
        if isinstance(spec, KernelSpecV2) and spec.weights:
            first_weight = slots.items[len(spec.inputs)][0]
        return cls(
            filename=filename,
            struct_name=struct_name,
            namespace=namespace,
            entry_scoped=entry_scoped,
            includes=includes,
            constants=constants,
            sm=sm,
            slots=slots,
            extra_constants=extra_constants,
            abi_checks=cls.abi_assertions(
                spec,
                slots,
                struct_name=struct_name,
                first_weight_name=first_weight,
                first_workspace_name=workspace_names[0] if workspace_names else None,
                first_output_name=output_names[0],
            ),
            spec=spec,
        )

    @classmethod
    def abi_assertions(
        cls,
        spec: KernelSpec | KernelSpecV2,
        slots: NamedSlots,
        *,
        struct_name: str,
        scratch_name: str = "Scratch",
        first_output_name: str | None = None,
        first_weight_name: str | None = None,
        first_workspace_name: str | None = None,
    ) -> tuple[str, ...]:
        """Generate compile-time ABI assertions guarded by #ifdef TIINY_SCRATCH_SLOT."""
        from ..spec import KernelSpecV2

        checks = [f"TIINY_NCORE == {spec.ncore}"]
        if isinstance(spec, KernelSpecV2):
            checks.append(f"TIINY_NUM_DATA_INPUTS == {len(spec.inputs)}")
            checks.append(f"TIINY_NUM_WEIGHTS == {len(spec.weights)}")
            checks.append(f"TIINY_NUM_WORKSPACES == {len(spec.workspaces)}")
            checks.append(f"TIINY_NUM_OUTPUTS == {len(spec.outputs)}")
        else:
            checks.append(f"TIINY_NUM_INPUTS == {len(spec.inputs)}")
        # Confirm referenced names exist in NamedSlots before emitting C++.
        slots.slot(scratch_name)
        checks.append(f"{struct_name}::PortSlots::{scratch_name} == TIINY_SCRATCH_SLOT")
        if first_weight_name is not None:
            slots.slot(first_weight_name)
            checks.append(f"{struct_name}::PortSlots::{first_weight_name} == TIINY_WEIGHT_SLOT")
        if first_workspace_name is not None:
            slots.slot(first_workspace_name)
            checks.append(f"{struct_name}::PortSlots::{first_workspace_name} == TIINY_WORKSPACE_SLOT")
        if first_output_name is not None:
            slots.slot(first_output_name)
            checks.append(f"{struct_name}::PortSlots::{first_output_name} == TIINY_OUTPUT_SLOT")
        return tuple(checks)

    def __post_init__(self) -> None:
        normalize_generated_header_name(self.filename)
        check_cpp_identifier(self.struct_name, "struct name")
        if self.namespace is not None:
            for part in self.namespace.split("::"):
                check_cpp_identifier(part, "namespace segment")
        if type(self.role_isolated) is not bool:
            raise TypeError("role_isolated must be a bool")
        if type(self.entry_scoped) is not bool:
            raise TypeError("entry_scoped must be a bool")
        if self.entry_scoped and not self.namespace:
            raise ValueError("entry_scoped requires a namespace to avoid colliding with the global entry function")
        if self.entry_scoped and self.role_isolated:
            raise ValueError("Choose either entry-scoped or anonymous role isolation")
        object.__setattr__(self, "includes", tuple(self.includes))
        object.__setattr__(self, "constants", tuple(tuple(item) for item in self.constants))
        object.__setattr__(self, "extra_constants", tuple(tuple(item) for item in self.extra_constants))
        object.__setattr__(self, "abi_checks", tuple(str(expr) for expr in self.abi_checks))
        fields = [name for _, name, _ in self.constants]
        if self.sm is not None:
            self.sm.validate_lifetimes()
            fields.append("Sm")
            sm_fields = [r.cpp_name for r in self.sm.regions] + [name for _, name, _ in self.extra_constants]
            self._check_members("Sm", sm_fields)
        elif self.extra_constants:
            raise ValueError("extra_constants requires an SM layout")
        if self.slots is not None:
            fields.extend(("PortSlots", "MemSpaces"))
            for scope in ("PortSlots", "MemSpaces"):
                self._check_members(scope, [name for name, _ in self.slots.items])
        self._check_members(self.struct_name, fields)

    @staticmethod
    def _check_members(scope: str, names: Sequence[str]) -> None:
        seen = {scope}
        for name in names:
            check_cpp_identifier(name, "member name")
            if name in seen:
                raise ValueError(f"Duplicate C++ member {scope}::{name}")
            seen.add(name)

    def render(self) -> str:
        lines = ["// Generated by tiiny_kernels.xh2.config_gen. Do not edit.", "#pragma once"]
        for inc in self.includes:
            lines.append(f"#include {inc}")
        lines.append("")

        ns_depth = 0
        if self.namespace:
            lines.append(f"namespace {self.namespace} {{")
            ns_depth += 1
        if self.entry_scoped:
            lines.extend(("#ifdef TIINY_ENTRY", "inline namespace TIINY_ENTRY {", "#endif"))
        if self.role_isolated:
            lines.append("namespace {")
            ns_depth += 1

        lines.append(f"struct {self.struct_name} {{")
        for cpp_type, name, expr in self.constants:
            lines.append(f"    static constexpr {cpp_type} {name} = {expr};")

        if self.sm is not None:
            if self.constants:
                lines.append("")
            lines.append("    struct Sm {")
            for region in self.sm.regions:
                lines.append(f"        static constexpr unsigned {region.cpp_name} = {region.offset}u;")
            for cpp_type, name, expr in self.extra_constants:
                lines.append(f"        static constexpr {cpp_type} {name} = {expr};")
            lines.append("    };")

        if self.slots is not None:
            if self.constants or self.sm is not None:
                lines.append("")
            lines.append("    struct PortSlots {")
            for name, idx in self.slots.items:
                lines.append(f"        static constexpr unsigned {name} = {idx}u;")
            lines.append("    };")
            lines.append("    struct MemSpaces {")
            for name, idx in self.slots.items:
                lines.append(f"        static constexpr unsigned {name} = {MEMSPACE_BASE + idx}u;")
            lines.append("    };")

        lines.append("};")
        if self.abi_checks:
            lines.append("#ifdef TIINY_SCRATCH_SLOT")
            for expr in self.abi_checks:
                lines.append(f"static_assert({expr});")
            lines.append("#endif")
        if self.entry_scoped:
            lines.extend(("#ifdef TIINY_ENTRY", "}", "#endif"))
        for _ in range(ns_depth):
            lines.append("}")
        return "\n".join(lines) + "\n"

    def as_tuple(self) -> tuple[str, str]:
        return (self.filename, self.render())

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.render().encode("utf-8")).hexdigest()
