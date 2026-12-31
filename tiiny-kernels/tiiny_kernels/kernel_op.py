"""Operator contract shared by the DSL, built-in operators and Craft."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .recipe import Kernel, TranslationUnit, _merge_defines
from .spec import KernelSpec, KernelSpecV2


if TYPE_CHECKING:
    import numpy as np
    import tiiny_ir as tir

    from .xh2.config_gen import ConfigHeader, NamedSlots
    from .xh2.craft import Registry
    from .xh2.execution import ExecutionPlan
    from .xh2.resources import SmLayout
    from .xh2.weights import WeightLayout


class ContractError(ValueError):
    """The declared and observed graph boundaries disagree."""


def checked_layouts(
    spec: KernelSpecV2, layouts: tuple[tuple[str, WeightLayout], ...] | tuple[WeightLayout, ...]
) -> dict[str, WeightLayout]:
    """Match host packing declarations to ABI slots even when another layout has the same size."""
    from .xh2.weights import WeightLayout

    named = {}
    ports = dict(spec.weights)
    fingerprints = dict(spec.weight_layouts)
    for item in layouts:
        # MoE tables already carry their ABI role. Other operators declare a slot name.
        name, layout = (item.role, item) if isinstance(item, WeightLayout) else item
        if name in named or not isinstance(layout, WeightLayout):
            raise ContractError(f"Expected one WeightLayout for slot {name!r}")
        if ports.get(name) != layout.port or fingerprints.get(name) != layout.fingerprint:
            raise ContractError(f"{name}: weight layout disagrees with the selected plan")
        named[name] = layout
    return named


class KernelOp(ABC):
    """Base contract for parameterized XH2 operators (Problem + Schedule -> Kernel)."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Canonical operator name."""

    @abstractmethod
    def spec(self) -> KernelSpec | KernelSpecV2:
        """Return the graph-facing ABI without emitting device code."""

    @abstractmethod
    def build(self) -> Kernel:
        """Construct the source-backed Kernel recipe for compilation."""

    @property
    def writable_inputs(self) -> tuple[int, ...]:
        """Indices of caller-owned data inputs updated in place by this operator."""
        return self.spec().writable_inputs

    def _checked_spec(self) -> KernelSpec | KernelSpecV2:
        spec = self.spec()
        # Older operators may still advertise writes via a class attribute.
        if type(self).writable_inputs is not KernelOp.writable_inputs and self.writable_inputs != spec.writable_inputs:
            raise ContractError(f"{self.name}: writable_inputs must agree with spec()")
        return spec

    @property
    def weight_layouts(self) -> tuple[tuple[str, WeightLayout], ...] | tuple[WeightLayout, ...]:
        """Layout declarations for host packing, keyed by slot or by the role of a MoE table."""
        return ()

    def pack_weights(self, values: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Pack named logical matrices for direct simulation or export using the selected layouts."""
        from .xh2.weights import pack_logical_weight

        spec = self._checked_spec()
        if not isinstance(spec, KernelSpecV2) or set(values) != set(dict(spec.weights)):
            raise ContractError("Expected exactly the selected plan's named weight slots")
        layouts = checked_layouts(spec, self.weight_layouts)
        fingerprints = dict(spec.weight_layouts)
        packed = {}
        for name, port in spec.weights:
            value = values[name]
            if name in fingerprints:
                if name not in layouts:
                    raise ContractError(f"{name}: missing layout for packed weight")
                value = pack_logical_weight(layouts[name], value)
            if value.shape != port.shape or value.dtype != port.dtype:
                raise ContractError(f"{name}: expected {port.dtype} weight of shape {port.shape}")
            packed[name] = value
        return packed

    @property
    def execution(self) -> ExecutionPlan | None:
        """Return the statically modeled command stream when one is available."""
        return None

    @property
    def sm_layout(self) -> SmLayout | None:
        """Return the per-tile storage plan used to emit a configuration header."""
        return None

    def validate_bundle(self, directory: Path) -> None:
        """Hook for operator-specific bundle validation before ABI/checksum verification."""
        del directory

    def _binding_contract(self, directory: Path) -> Kernel | KernelSpec | KernelSpecV2:
        self.validate_bundle(directory)
        return as_kernel(self)

    def verify(self, directory: str | Path) -> Path:
        """Validate and verify a precompiled bundle directory against this operator."""
        from .xh2.bundle import verify_bundle

        path = Path(directory).expanduser().resolve()
        verify_bundle(path, self._binding_contract(path))
        return path

    def compile(self, cache: str | Path, *, debug: bool = False, strict_odr: bool = False) -> Path:
        """Compile the operator with the same debug and archive checks as its recipe."""
        return as_kernel(self).compile(cache, debug=debug, strict_odr=strict_odr)

    def bind(
        self, directory: str | Path, *, reference: tir.Stage | None = None, name: str | None = None
    ) -> tir.ExternalStage:
        """Attach a verified bundle directory as a Tiiny IR ExternalStage."""
        from .xh2.craft import bind as craft_bind

        path = Path(directory).expanduser().resolve()
        return craft_bind(path, kernel=self._binding_contract(path), reference=reference, name=name)

    def stage(
        self, registry: Registry, *, reference: tir.Stage | None = None, name: str | None = None
    ) -> tir.ExternalStage:
        """Compile via `registry` and return a bound Tiiny IR ExternalStage."""
        directory = registry.compile(as_kernel(self))
        return self.bind(directory, reference=reference, name=name)

    def export(
        self,
        output_dir: str | Path,
        *,
        cache: str | Path,
        weights: Mapping[str, np.ndarray] | None = None,
        input_names: Sequence[str] | None = None,
    ) -> tir.Artifact:
        """Compile and export a standalone HMM from this operator."""
        return as_kernel(self).export(output_dir, cache=cache, weights=weights, input_names=input_names)

    def export_case(
        self,
        inputs: Sequence[np.ndarray],
        reference: np.ndarray | tuple[np.ndarray, ...],
        output_dir: str | Path,
        *,
        cache: str | Path,
        weights: Mapping[str, np.ndarray] | None = None,
    ) -> Path:
        """Export a standalone graph and explicit test data for offline device validation."""
        return as_kernel(self).export_case(inputs, reference, output_dir, cache=cache, weights=weights)

    @classmethod
    def supports(cls, *args: Any, **kwargs: Any) -> bool:
        """Check geometry, schedule and port constraints without invoking the device toolchain."""
        try:
            cls(*args, **kwargs)._checked_spec()
        except (TypeError, ValueError):
            return False
        return True


@dataclass(frozen=True)
class KernelPlan:
    """Validated static contract, resources and optional generated header for a KernelOp."""

    spec: KernelSpec | KernelSpecV2
    sm: SmLayout | None = None
    execution: ExecutionPlan | None = None
    config: ConfigHeader | None = None
    weight_layouts: tuple[tuple[str, WeightLayout], ...] = ()
    slots: NamedSlots | None = None
    variant: str | None = None
    defines: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.spec, KernelSpecV2) and self.weight_layouts:
            checked_layouts(self.spec, self.weight_layouts)
        if self.config is not None:
            if self.config.spec is not None and self.config.spec != self.spec:
                raise ValueError(f"{self.spec.name}: ConfigHeader spec disagrees with KernelPlan.spec")
            if self.sm is None and self.config.sm is not None:
                object.__setattr__(self, "sm", self.config.sm)
            elif self.sm is not None and self.config.sm is not None and self.sm != self.config.sm:
                raise ValueError(f"{self.spec.name}: KernelPlan.sm disagrees with ConfigHeader.sm")
            if self.slots is None and self.config.slots is not None:
                object.__setattr__(self, "slots", self.config.slots)
            elif self.slots is not None and self.config.slots is not None and self.slots != self.config.slots:
                raise ValueError(f"{self.spec.name}: KernelPlan.slots disagrees with ConfigHeader.slots")

        if self.sm is not None:
            if self.config is None or self.config.sm is None:
                self.sm.validate_lifetimes()
            if self.execution is not None:
                self.execution.validate_layout(self.sm)

    @property
    def config_header(self) -> ConfigHeader | None:
        return self.config

    def _headers(self, extra: tuple[tuple[str, str], ...]) -> tuple[tuple[str, str], ...]:
        return extra if self.config is None else (self.config.as_tuple(), *extra)

    def unit_from_file(
        self,
        path: str | Path,
        *,
        name: str,
        defines: tuple[tuple[str, str], ...] = (),
        generated_headers: tuple[tuple[str, str], ...] = (),
        include_dirs: tuple[Path, ...] = (),
    ) -> TranslationUnit:
        """Share the plan's configuration with a support unit that uses the same specialization."""
        if self.config is not None and self.config.entry_scoped:
            raise ValueError("An entry_scoped configuration cannot be shared with a support translation unit")
        return TranslationUnit.from_file(
            name,
            Path(path),
            defines=_merge_defines(self.defines, defines),
            generated_headers=self._headers(generated_headers),
            include_dirs=include_dirs,
        )

    def _build_options(
        self,
        *,
        defines: tuple[tuple[str, str], ...] = (),
        generated_headers: tuple[tuple[str, str], ...] = (),
        variant: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if "sm_layout" in kwargs or "execution" in kwargs:
            raise ValueError("Set SM and execution on KernelPlan before building the recipe")
        return dict(
            generated_headers=self._headers(generated_headers),
            sm_layout=self.sm,
            execution=self.execution,
            variant=self.variant if variant is None else variant,
            defines=(*self.defines, *defines),
            **kwargs,
        )

    def from_file(self, source: str | Path, *, name: str | None = None, **kwargs: Any) -> Kernel:
        """Build the file entry for this ABI, optionally changing its graph name."""
        spec = self.spec if name is None else replace(self.spec, name=name)
        return Kernel.from_file(spec, source, **self._build_options(**kwargs))

    def from_source(self, source: str, **kwargs: Any) -> Kernel:
        """Attach the same plan to a generated DSL entry, including its expression source map."""
        return Kernel.from_spec(self.spec, source, **self._build_options(**kwargs))


class PlannedKernelOp(KernelOp):
    """Lightweight KernelOp base that caches one validated KernelPlan and removes build glue."""

    @abstractmethod
    def build_plan(self) -> KernelPlan:
        """Validate geometry/schedule and return the authoritative KernelPlan."""

    @property
    def plan(self) -> KernelPlan:
        cached = self.__dict__.get("_plan")
        if cached is None:
            cached = self.build_plan()
            object.__setattr__(self, "_plan", cached)
        return cached

    def __post_init__(self) -> None:
        _ = self.plan

    def spec(self, *, name: str | None = None) -> KernelSpec | KernelSpecV2:
        base = self.plan.spec
        return base if name is None else replace(base, name=name)

    @property
    def sm_layout(self) -> SmLayout | None:
        return self.plan.sm

    @property
    def execution(self) -> ExecutionPlan | None:
        return self.plan.execution

    @property
    def weight_layouts(self) -> tuple[tuple[str, WeightLayout], ...]:
        return self.plan.weight_layouts

    def from_file(self, source: str | Path, *, name: str | None = None, **kwargs: Any) -> Kernel:
        return self.plan.from_file(source, name=name, **kwargs)


def as_kernel(kernel: Kernel | KernelOp) -> Kernel:
    """Resolve an operator before compilation, simulation or graph binding."""
    if isinstance(kernel, KernelOp):
        spec = kernel._checked_spec()
        recipe = kernel.build()
        built = recipe.spec
        if built != spec:
            if type(built) is type(spec):
                mismatch = ", ".join(f.name for f in fields(spec) if getattr(built, f.name) != getattr(spec, f.name))
            else:
                mismatch = f"{type(built).__name__} vs {type(spec).__name__}"
            raise ContractError(f"{kernel.name}: build().spec disagrees with spec() ({mismatch})")
        return recipe
    if not isinstance(kernel, Kernel):
        raise TypeError("expected a Kernel or KernelOp, use fn.specialize(shape) for a DSL function")
    return kernel
