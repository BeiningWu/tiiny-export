"""Match a logical task matrix to the exact layout declared by a compiled entry."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from ..kernel_op import ContractError, checked_layouts
from ..spec import KernelSpec, KernelSpecV2, Port
from ..weights import WeightSpec


if TYPE_CHECKING:
    from ..xh2.weights import WeightLayout


def resolve_weights(
    ports: Mapping[str, Port],
    logical: Mapping[str, WeightSpec],
    spec: KernelSpec | KernelSpecV2,
    layouts: tuple[tuple[str, WeightLayout], ...] | tuple[WeightLayout, ...] = (),
) -> tuple[tuple[str, WeightLayout], ...]:
    """Keep direct ABI weights intact. Packing requires both port and fingerprint agreement."""
    actual = spec.weights if isinstance(spec, KernelSpecV2) else ()
    if tuple(ports) != tuple(name for name, _ in actual):
        raise ContractError(f"mismatched weights: expected {tuple(ports)}, got {tuple(k for k, _ in actual)}")
    if not isinstance(spec, KernelSpecV2) or not actual:
        return ()

    from ..xh2.weights import WeightLayout

    by_name = checked_layouts(spec, layouts)
    fingerprints = dict(spec.weight_layouts)
    conversions = []
    for name, physical in actual:
        source = ports[name]
        if name not in logical and source == physical:
            continue
        if name not in fingerprints or source.dtype not in ("float16", "float32") or len(source.shape) != 2:
            raise ContractError(f"mismatched weights: expected {source!r} for {name}, got {physical!r}")

        # A raw weighted recipe carries only a digest. Infer the standard W8 layout
        # solely when that digest and the complete port confirm its identity.
        layout = by_name.get(name)
        try:
            requested = logical.get(name) or WeightSpec.linear(source.shape[1], source.shape[0])
            if layout is None:
                matched = []
                parsed = False
                primary_error: ValueError | None = None
                for role in ("linear", "linear_k_sharded", "linear_padded", "shared_gate", "shared_up", "shared_down"):
                    try:
                        candidate = WeightLayout.from_spec(requested, role=role)
                    except ValueError as error:
                        if role == "linear":
                            primary_error = error
                        continue
                    parsed = True
                    if (
                        candidate.weight_spec == requested
                        and candidate.logical_shape == source.shape
                        and candidate.fingerprint == fingerprints[name]
                        and candidate.port == physical
                    ):
                        matched.append(candidate)
                if len(matched) == 1:
                    layout = matched[0]
                elif len(matched) > 1:
                    raise ContractError(f"{name}: ambiguous logical weight layout")
                elif parsed:
                    raise ValueError("logical weight and compiled weight layout disagree")
                elif primary_error is not None:
                    raise primary_error
                else:
                    raise ValueError("logical weight and compiled weight layout disagree")
        except ValueError as error:
            raise ContractError(f"{name}: {error}") from error
        if (
            layout.weight_spec != requested
            or layout.logical_shape != source.shape
            or layout.fingerprint != fingerprints[name]
            or layout.port != physical
        ):
            raise ContractError(f"{name}: logical weight and compiled weight layout disagree")
        conversions.append((name, layout))
    return tuple(conversions)
