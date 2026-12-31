"""Bind a Craft SSFP operand pair to one versioned, read-only XH2 weight port."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from typing import TYPE_CHECKING

from tiiny_craft.weights.registry import BindingRegistry, QuantizationWeight


if TYPE_CHECKING:
    import tiiny_ir as tir

    from tiiny_craft import ProgramDefinition
    from tiiny_kernels.spec import KernelSpecV2
    from tiiny_kernels.xh2.weights import WeightLayout


@dataclass(frozen=True)
class PackedWeight:
    """A physical constant derived from one registered projection, without checkpoint data.

    `source_layer` names the checkpoint layer. Its use as row 0, 1, ... in any number
    of execution loops is independent of that identity.
    """

    group: QuantizationWeight
    layout: WeightLayout
    source_layer: int
    role: str

    def __post_init__(self) -> None:
        from tiiny_kernels.xh2.weights import WeightLayout

        if not isinstance(self.group, QuantizationWeight) or not isinstance(self.layout, WeightLayout):
            raise TypeError("packed weights require a Craft SSFP group and an XH2 WeightLayout")
        if type(self.source_layer) is not int or self.source_layer < 0:
            raise ValueError("source_layer must be a nonnegative integer")
        group, layout = self.group, self.layout
        spec = layout.weight_spec
        if (
            self.role != layout.role
            or group.kind != spec.kind
            or group.experts != spec.experts
            or group.bits != spec.quant.bits
            or group.source.shape != spec.shape
            or (group.mantissa.shape, group.mantissa.dtype) != (spec.mantissa_shape, spec.quant.mantissa_dtype)
            or (group.scale.shape, group.scale.dtype) != (spec.scale_shape, spec.quant.scale_dtype)
        ):
            raise ValueError(f"{group.source.name}: SSFP projection does not match the {layout.role} layout")

    @property
    def operands(self) -> tuple[str, str]:
        m, s = self.group.operands
        return m.logical or m.name, s.logical or s.name

    def to_dict(self) -> dict:
        return {
            "source_layer": self.source_layer,
            "role": self.role,
            "source_dtype": self.group.source.dtype,
            "quantization": self.group.to_manifest(),
            "layout": self.layout.to_dict(),
            "layout_fingerprint": self.layout.fingerprint,
        }

    @classmethod
    def from_dict(cls, value: dict, registry: BindingRegistry) -> PackedWeight:
        """Reattach only to the original logical source and its exact transform plan."""
        from tiiny_kernels.xh2.weights import WeightLayout

        layout = WeightLayout.from_dict(value["layout"])
        for entry in registry.catalog():
            if isinstance(entry, QuantizationWeight) and entry.to_manifest() == value["quantization"]:
                result = cls(entry, layout, value["source_layer"], value["role"])
                if result.to_dict() == value:
                    return result
        raise ValueError("packed declaration disagrees with the registered SSFP source or layout")

    @cached_property
    def key(self) -> str:
        from tiiny_kernels.xh2.craft import packed_weight_key

        identity = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode()
        return packed_weight_key(self.layout.fingerprint, hashlib.sha256(identity).hexdigest())

    def binding(self, spec: KernelSpecV2, name: str = "weight") -> tir.ConstantBinding:
        """Check the private layout even when another projection has the same byte span."""
        import tiiny_ir as tir

        port = dict(spec.weights).get(name)
        if dict(spec.weight_layouts).get(name) != self.layout.fingerprint or port != self.layout.port:
            raise ValueError(f"{name}: kernel weight layout differs from packed declaration")
        return tir.ConstantBinding(self.key, port.spec())


def pack_layer_weights(
    registry: BindingRegistry,
    *,
    spec: KernelSpecV2,
    weight_layouts: Mapping[str, WeightLayout],
    sources: Mapping[str, Sequence[str]],
    layer_indices: Sequence[int] | None = None,
) -> tuple[dict[str, tir.ConstantBinding | tir.LayerBinding], tuple[PackedWeight, ...]]:
    """Build ``PackedWeight`` bindings (single ``ConstantBinding`` or ``LayerBinding``) from a Craft registry."""
    import tiiny_ir as tir

    if not weight_layouts:
        raise ValueError("weight_layouts must be nonempty")
    if set(weight_layouts) != set(sources):
        raise ValueError("weight_layouts and sources must declare the same weight names")
    groups: dict[str, QuantizationWeight] = {}
    for entry in registry.catalog():
        if isinstance(entry, QuantizationWeight):
            source_name = entry.source.name
            if source_name in groups:
                raise ValueError(f"{source_name}: duplicate registered SSFP QuantizationWeight")
            groups[source_name] = entry

    bindings: dict[str, tir.ConstantBinding | tir.LayerBinding] = {}
    declarations: list[PackedWeight] = []
    for name, layout in weight_layouts.items():
        keys = tuple(sources[name])
        if not keys:
            raise ValueError(f"{name}: expected at least one source weight key")
        layers = tuple(range(len(keys))) if layer_indices is None else tuple(layer_indices)
        if len(layers) != len(keys):
            raise ValueError(f"{name}: layer_indices length disagrees with source key count")
        row_bindings = []
        for source_layer, key in zip(layers, keys, strict=True):
            group = groups.get(key)
            if group is None:
                raise ValueError(f"{key}: expected a registered SSFP QuantizationWeight")
            decl = PackedWeight(group, layout, source_layer, layout.role)
            declarations.append(decl)
            row_bindings.append(decl.binding(spec, name))
        if len(row_bindings) == 1:
            bindings[name] = row_bindings[0]
        else:
            if not hasattr(tir, "LayerBinding"):
                raise RuntimeError("per-layer packed weights require a Tiiny IR SDK with LayerBinding support")
            bindings[name] = tir.LayerBinding(tuple(row_bindings))
    return bindings, tuple(declarations)


def replace_packed_component(
    definition: ProgramDefinition,
    component: str,
    stage: tir.ExternalStageV2,
    *,
    spec: KernelSpecV2,
    weight_layouts: Mapping[str, WeightLayout],
    sources: Mapping[str, Sequence[str]],
    extra_bindings: Mapping[str, tir.ConstantBinding | tir.LayerBinding] | None = None,
    layer_indices: Sequence[int] | None = None,
) -> tuple[ProgramDefinition, tuple[PackedWeight, ...]]:
    """Replace one stateless Craft component with a packed-weight ``ExternalStageV2``."""
    from tiiny_kernels.xh2.craft import replace_component

    bindings, packed_weights = pack_layer_weights(
        definition.weight_registry,
        spec=spec,
        weight_layouts=weight_layouts,
        sources=sources,
        layer_indices=layer_indices,
    )
    if extra_bindings:
        overlap = set(bindings) & set(extra_bindings)
        if overlap:
            raise ValueError(f"{component}: extra_bindings overlaps packed weight names {sorted(overlap)}")
        all_bindings = {**bindings, **extra_bindings}
    else:
        all_bindings = bindings
    updated_program = replace_component(definition.program, component, stage, weight_bindings=all_bindings)
    return replace(definition, program=updated_program), packed_weights
