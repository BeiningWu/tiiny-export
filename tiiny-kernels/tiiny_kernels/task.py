"""Named, fixed-shape computations with an independent correctness contract."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from functools import cached_property
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

from .compiler.api import KernelFunction
from .compiler.plan import Plan
from .kernel_op import ContractError, KernelOp
from .recipe import Kernel
from .spec import KernelSpec, KernelSpecV2, Port, make_spec
from .weights import WeightSpec


if TYPE_CHECKING:
    import numpy as np

    from .evaluation.fixtures import Fixtures
    from .evaluation.trial import Trial
    from .xh2.isim import SimOptions
    from .xh2.weights import WeightLayout


Implementation = KernelFunction | KernelOp | Kernel


@dataclass(frozen=True)
class Tensor:
    """A logical tensor using the standard dense XH2 layout. Use Port for an explicit layout."""

    dtype: str
    shape: Sequence[int]

    def __post_init__(self) -> None:
        dtype = {"fp16": "float16", "fp32": "float32"}.get(self.dtype, self.dtype)
        if dtype not in ("float16", "float32", "int8", "int32"):
            raise ValueError(f"unknown tensor dtype {self.dtype!r}")
        shape = tuple(self.shape)
        if not shape or any(type(n) is not int or n <= 0 for n in shape):
            raise ValueError("expected positive static dimensions")
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "dtype", dtype)

    def port(self) -> Port:
        width = self.shape[-1]
        block = 1
        if self.dtype == "float16":
            block = 128 if width == 1 or width % 128 == 0 else 64
        elif self.dtype == "int8":
            block = 256
        layout = "NativeLayout" if block == 1 else f"{block}C"
        return Port(tuple(self.shape), layout, (1,) * (len(self.shape) - 1) + (block,), self.dtype)


@dataclass(frozen=True)
class Bitwise:
    """Require equal finite output bytes including the sign of zero."""


@dataclass(frozen=True, kw_only=True)
class AllClose:
    """Require abs(actual - reference) <= atol + rtol * abs(reference) for every element."""

    atol: float
    rtol: float

    def __post_init__(self) -> None:
        if any(type(t) not in (float, int) or not math.isfinite(t) or t < 0 for t in (self.rtol, self.atol)):
            raise ValueError("tolerances must be finite and nonnegative")


@dataclass(frozen=True, kw_only=True)
class CosineL2:
    """Require both angular and relative L2 agreement on each complete output tensor."""

    min_cosine: float
    max_relative_l2: float

    def __post_init__(self) -> None:
        if type(self.min_cosine) not in (float, int) or not -1 <= self.min_cosine <= 1:
            raise ValueError("min_cosine must be between -1 and 1")
        if type(self.max_relative_l2) not in (float, int) or not 0 <= self.max_relative_l2 < math.inf:
            raise ValueError("max_relative_l2 must be finite and nonnegative")


def _ports(ports: Mapping[str, Port | Tensor]) -> Mapping[str, Port]:
    result = {}
    for name, value in ports.items():
        if not isinstance(name, str) or not name.isidentifier():
            raise ValueError(f"invalid port name {name!r}")
        port = value.port() if isinstance(value, Tensor) else value
        if not isinstance(port, Port):
            raise TypeError(f"{name} must be a Tensor or Port")
        port.describe(0, name)
        result[name] = port
    return MappingProxyType(result)


@dataclass(frozen=True, kw_only=True, eq=False)
class Task:
    """One bucket of a stateless computation. The evaluator owns the inputs, weights and oracle."""

    name: str
    inputs: Mapping[str, Tensor | Port]
    reference: Callable
    outputs: Mapping[str, Tensor | Port] | None = None
    weights: Mapping[str, Tensor | Port | WeightSpec] = field(default_factory=dict)
    weight_specs: Mapping[str, WeightSpec] = field(default_factory=dict)
    accuracy: Bitwise | AllClose | CosineL2 = Bitwise()
    bucket: str = "default"
    seed: int = 996
    samples: Mapping[str, Mapping[str, np.ndarray]] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not all(isinstance(v, str) and v.strip() for v in (self.name, self.bucket)):
            raise ValueError("provide a task name and bucket")
        if not callable(self.reference) or not isinstance(self.accuracy, (Bitwise, AllClose, CosineL2)):
            raise TypeError("expected a reference callable and Bitwise, AllClose or CosineL2 accuracy")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if not self.inputs or self.outputs == {}:
            raise ValueError("declare at least one input and output")
        if self.inputs.keys() & self.weights.keys():
            raise ValueError("data and weight names must be disjoint")
        object.__setattr__(self, "inputs", _ports(self.inputs))
        declared = dict(self.weight_specs)
        weights = dict(self.weights)
        first = next(iter(self.samples.values())) if self.samples else {}
        for name, weight in weights.items():
            if isinstance(weight, WeightSpec):
                if declared.setdefault(name, weight) != weight:
                    raise ValueError(f"{name}: conflicting weight declarations")
                dtype = str(getattr(first.get(name), "dtype", "float16"))
                weights[name] = Tensor(dtype, weight.shape)
        ports = _ports(weights)
        for name, declaration in declared.items():
            if not isinstance(declaration, WeightSpec) or name not in ports:
                raise ValueError(f"{name}: expected a WeightSpec for a declared weight")
            source = ports[name]
            if source.shape != declaration.shape or source.dtype not in ("float16", "float32"):
                raise ValueError(f"{name}: expected a floating matrix matching the logical weight shape")
        object.__setattr__(self, "weights", ports)
        object.__setattr__(self, "weight_specs", MappingProxyType(declared))
        object.__setattr__(self, "outputs", _ports(self.outputs or {"out": next(iter(self.inputs.values()))}))
        if not declared:
            self.spec()
        if self.samples is not None:
            from .evaluation.fixtures import freeze_samples

            object.__setattr__(self, "samples", freeze_samples(self.samples))

    @classmethod
    def from_plan(
        cls,
        plan: Plan,
        *,
        samples: Mapping[str, Mapping[str, np.ndarray]] | None = None,
        reference: Callable | None = None,
        accuracy: Bitwise | AllClose | CosineL2 = Bitwise(),
        bucket: str = "default",
    ) -> Task:
        """Freeze public DSL ports and logical matrices for a study without exposing packed bytes."""
        if not isinstance(plan, Plan):
            raise TypeError("Expected a DSL Plan")
        spec = plan.spec()
        weights: dict[str, Port | WeightSpec] = dict(spec.weights) if isinstance(spec, KernelSpecV2) else {}
        weights.update((name, layout.weight_spec) for name, layout in plan.weight_layouts)
        names = ("out",) if len(spec.outputs) == 1 else tuple(f"out{i}" for i in range(len(spec.outputs)))

        def evaluate(**values):
            # DSL operands may be positional-only or interleave data and read-only parameters.
            return plan.function(*(values[name] for name in plan.program.names))

        task = cls(
            name=plan.name,
            inputs=dict(zip(plan.input_names, spec.inputs, strict=True)),
            outputs=dict(zip(names, spec.outputs, strict=True)),
            weights=weights,
            reference=evaluate if reference is None else reference,
            samples=samples,
            accuracy=accuracy,
            bucket=bucket,
        )
        task.validate(spec, layouts=plan.weight_layouts)
        return task

    def spec(self, *, workspaces: Sequence[Port] = (), ncore: int = 2) -> KernelSpec | KernelSpecV2:
        """Create a C++ entry contract. Private workspaces belong to the implementation."""
        if self.weight_specs:
            raise ContractError("Logical weights require a selected implementation. Use task.plan(op).spec()")
        return make_spec(
            self.name,
            tuple(self.inputs.values()),
            tuple(self.outputs.values()),
            weights=tuple(self.weights.items()),
            workspaces=tuple(workspaces),
            ncore=ncore,
        )

    def describe(self) -> dict:
        """Read the task boundary without invoking the reference, compiler or simulator."""
        description = dict(
            name=self.name,
            bucket=self.bucket,
            target="xh2",
            inputs=[dict(name=k, **asdict(port)) for k, port in self.inputs.items()],
            weights=[dict(name=k, **asdict(port)) for k, port in self.weights.items()],
            outputs=[dict(name=k, **asdict(port)) for k, port in self.outputs.items()],
            accuracy=dict(kind=type(self.accuracy).__name__, **asdict(self.accuracy)),
            samples=list(self.samples) if self.samples is not None else ["generated"],
            seed=self.seed if self.samples is None else None,
        )

        if self.weight_specs:
            description["weight_specs"] = {k: v.to_dict() for k, v in self.weight_specs.items()}
        return description

    def validate(
        self,
        spec: KernelSpec | KernelSpecV2,
        *,
        layouts: tuple[tuple[str, WeightLayout], ...] | tuple[WeightLayout, ...] = (),
    ) -> tuple[tuple[str, WeightLayout], ...]:
        """Match public ports and return any verified logical-to-physical weight conversions."""
        from .evaluation.weights import resolve_weights

        if spec.writable_inputs:
            raise ContractError("Task requires stateless kernels and cannot validate writable_inputs")
        for role, expected, actual in (
            ("inputs", tuple(self.inputs.values()), spec.inputs),
            ("outputs", tuple(self.outputs.values()), spec.outputs),
        ):
            if expected != actual:
                raise ContractError(f"mismatched {role}: expected {expected!r}, got {actual!r}")

        return resolve_weights(self.weights, self.weight_specs, spec, layouts)

    def plan(self, implementation: Implementation) -> Kernel | KernelOp:
        """Resolve a DSL formula, a hand-written recipe or a parameterized operator."""
        if isinstance(implementation, KernelFunction):
            shapes = {key: port.shape for key, port in {**self.inputs, **self.weights}.items()}
            implementation = implementation.plan(shapes, weights=self.weight_specs)
        if isinstance(implementation, Plan) and tuple(self.inputs) != implementation.input_names:
            raise ContractError(f"expected DSL input order {tuple(self.inputs)}, got {implementation.input_names}")
        if not isinstance(implementation, (KernelOp, Kernel)):
            raise TypeError("expected a DSL kernel, KernelOp or Kernel")
        if isinstance(implementation, Kernel):
            self.validate(implementation.spec)
        else:
            self.validate(implementation._checked_spec(), layouts=implementation.weight_layouts)
        return implementation

    @cached_property
    def fixtures(self) -> Fixtures:
        """Materialize the independent reference only once per task."""
        from .evaluation.fixtures import Fixtures

        return Fixtures.create(self)

    def evaluate(
        self,
        implementation: Implementation,
        *,
        directory: str | Path = "work_dirs/tiiny-kernels",
        options: SimOptions | None = None,
    ) -> Trial:
        """Evaluate a single implementation using the same driver as a multi-candidate study."""
        from .study import Study

        return Study(self, {"candidate": implementation}).check("candidate", directory=directory, options=options)
