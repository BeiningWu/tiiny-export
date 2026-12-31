"""A static Python kernel front end. Lowering never evaluates the user's function."""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import CellType, FunctionType
from typing import TYPE_CHECKING, Generic, ParamSpec, TypeVar

from ..recipe import Kernel
from ..weights import WeightSpec
from .frontend import Parser, Program
from .plan import Plan, data_input_names
from .schedules import Schedule, ScheduleSpec
from .shapes import ShapeSpec, normalize_shape


if TYPE_CHECKING:
    import numpy as np
    import tiiny_ir as tir


_Args = ParamSpec("_Args")
_Result = TypeVar("_Result")


def _data_input_names(program: Program, recipe: Kernel) -> tuple[str, ...]:
    return data_input_names(program, recipe.spec)


Specialization = Plan


class KernelFunction(Generic[_Args, _Result]):
    """A callable host reference and its statically parsed device program."""

    def __init__(self, fn: Callable[_Args, _Result]) -> None:
        if not isinstance(fn, FunctionType):
            raise TypeError("@kernel expects a Python function defined in a source file")
        functools.update_wrapper(self, fn)
        self.name = fn.__name__
        self.program = Parser(fn).parse()
        # Keep host constants identical to the compiled program if the factory rebinds a free variable.
        closure = tuple(CellType(c.cell_contents) for c in fn.__closure__) if fn.__closure__ else None
        self.reference = FunctionType(fn.__code__, dict(fn.__globals__), fn.__name__, closure=closure)
        self.ir = self.program.nodes
        self.arity = len(self.program.names)

    def __call__(self, *args: _Args.args, **kwargs: _Args.kwargs) -> _Result:
        """Run the NumPy reference on explicit host arguments."""
        return self.reference(*args, **kwargs)

    def plan(
        self,
        shape: ShapeSpec,
        *,
        schedule: ScheduleSpec = Schedule(),
        out_features: int | None = None,
        weights: Mapping[str, WeightSpec] | None = None,
        implementation: str = "auto",
    ) -> Plan:
        """Select an implementation from logical shapes and optional quantized weight declarations."""
        if weights is not None and (
            not isinstance(weights, Mapping) or not all(isinstance(w, WeightSpec) for w in weights.values())
        ):
            raise TypeError("plan weights must be a mapping of argument names to WeightSpec declarations")
        if weights and isinstance(shape, Mapping):
            # The logical matrix already supplies its dimensions. Check redundant declarations as well.
            shape = {**{name: weight.shape for name, weight in weights.items()}, **shape}
        return Plan(
            self,
            normalize_shape(shape, self.program.names),
            schedule,
            out_features,
            tuple(weights.items()) if weights else (),
            implementation,
        )

    specialize = plan

    def build(
        self,
        shape: ShapeSpec,
        *,
        schedule: ScheduleSpec = Schedule(),
        out_features: int | None = None,
        weights: Mapping[str, WeightSpec] | None = None,
        implementation: str = "auto",
    ) -> Kernel:
        """Validate the static shapes and schedule and lower to a C++ recipe."""
        return self.plan(
            shape, schedule=schedule, out_features=out_features, weights=weights, implementation=implementation
        ).build()

    def compile(
        self,
        shape: ShapeSpec,
        cache: str | Path,
        *,
        schedule: ScheduleSpec = Schedule(),
        out_features: int | None = None,
        weights: Mapping[str, WeightSpec] | None = None,
        implementation: str = "auto",
        debug: bool = False,
        strict_odr: bool = False,
    ) -> Path:
        """Build or reuse a checksummed archive for this specialization."""
        return self.build(
            shape, schedule=schedule, out_features=out_features, weights=weights, implementation=implementation
        ).compile(cache, debug=debug, strict_odr=strict_odr)

    def export(
        self,
        shape: ShapeSpec,
        output_dir: str | Path,
        *,
        cache: str | Path,
        weights: Mapping[str, np.ndarray] | None = None,
        schedule: ScheduleSpec = Schedule(),
        out_features: int | None = None,
        implementation: str = "auto",
    ) -> tir.Artifact:
        """Compile and export a standalone HMM. No implicit tuning or device execution."""
        kernel = self.build(shape, schedule=schedule, out_features=out_features, implementation=implementation)
        return kernel.export(
            output_dir, cache=cache, weights=weights, input_names=_data_input_names(self.program, kernel)
        )

    def export_case(
        self,
        shape: ShapeSpec,
        inputs: Sequence[np.ndarray],
        output_dir: str | Path,
        *,
        cache: str | Path,
        reference: np.ndarray | tuple[np.ndarray, ...] | None = None,
        weights: Mapping[str, np.ndarray] | None = None,
        schedule: ScheduleSpec = Schedule(),
        out_features: int | None = None,
        implementation: str = "auto",
    ) -> Path:
        """Export a standalone graph and test data, computing the NumPy reference when omitted."""
        if reference is None:
            if weights:
                raise ValueError("supply an explicit reference for a weighted kernel")
            reference = self(*inputs)
        kernel = self.build(shape, schedule=schedule, out_features=out_features, implementation=implementation)
        return kernel.export_case(inputs, reference, output_dir, cache=cache, weights=weights)


def kernel(fn: Callable[_Args, _Result]) -> KernelFunction[_Args, _Result]:
    """Define a statically compiled XH2 function in a Python source file."""
    return KernelFunction(fn)
