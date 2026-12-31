"""Extra kernel metadata for graph construction, independent of the SDK ABI."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import tiiny_ir as tir


@dataclass(frozen=True, kw_only=True)
class DeclaredStage(tir.ExternalStage):
    """Keep input write effects visible to graph transforms."""

    writable_inputs: tuple[int, ...] = ()


@dataclass(frozen=True, kw_only=True)
class ReferencedStage(DeclaredStage):
    """The SDK visits block during capture and selects ExternalStage during device preparation."""

    block: Callable = field(kw_only=True)


if hasattr(tir, "ExternalStageV2"):

    @dataclass(frozen=True, kw_only=True)
    class DeclaredStageV2(tir.ExternalStageV2):
        """Preserve input write effects and private layouts absent from TensorSpec."""

        weight_layouts: tuple[tuple[str, str], ...] = ()
        writable_inputs: tuple[int, ...] = ()
