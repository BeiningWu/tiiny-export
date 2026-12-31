"""Two-core XH2 projection with a prepacked weight port and FP16 row output."""

from __future__ import annotations

from dataclasses import InitVar, dataclass, field
from pathlib import Path
from typing import ClassVar

from ...kernel_op import KernelPlan, PlannedKernelOp
from ...recipe import Kernel
from ...spec import KernelSpec, KernelSpecV2, Port
from ...weights import WeightSpec
from ...xh2.config_gen import ConfigHeader
from ...xh2.execution import ExecutionPlan
from ...xh2.linear import CORES, LinearLayout
from ...xh2.lut import preset_table
from ...xh2.weights import WeightLayout


_ROOT = Path(__file__).resolve().parent


def _validate_linear_slots(
    residual: bool,
    input_index: int,
    residual_index: int | None,
    *,
    in_features: int,
    out_features: int,
) -> tuple[int, int | None]:
    if type(input_index) is not int:
        raise ValueError(f"input_index must be an int, got {input_index!r}")
    if not residual:
        if input_index != 0 or residual_index is not None:
            raise ValueError("Non-residual Linear requires input_index == 0 and residual_index is None")
        return 0, None
    if residual_index is None:
        if input_index != 0:
            raise ValueError("residual_index must be specified explicitly when input_index != 0")
        res_idx = 1
    else:
        if type(residual_index) is not int:
            raise ValueError(f"residual_index must be an int or None, got {residual_index!r}")
        res_idx = residual_index
    if (input_index, res_idx) == (0, 0):
        if in_features != out_features:
            raise ValueError("Self-residual requires in_features == out_features")
        return 0, 0
    if (input_index, res_idx) in ((0, 1), (1, 0)):
        return input_index, res_idx
    raise ValueError("Residual input indices must be (0, 0) for self-residual or (0, 1) / (1, 0)")


@dataclass(frozen=True)
class LinearProblem:
    """Logical bias-free projection geometry, before device tiling or sharding."""

    rows: int
    in_features: int
    out_features: int

    def __post_init__(self) -> None:
        if any(type(n) is not int or n <= 0 for n in (self.rows, self.in_features, self.out_features)):
            raise ValueError("Linear dimensions must be positive integers")

    @property
    def layout(self) -> LinearLayout:
        return LinearLayout(self.rows, self.in_features, self.out_features)

    @property
    def columns_per_core(self) -> int:
        return self.out_features // CORES

    @property
    def weight_size(self) -> int:
        return WeightLayout.linear(self.in_features, self.out_features).nbytes


@dataclass(frozen=True)
class LinearSchedule:
    """Hardware execution policy for two-core XH2 projections."""

    pack_vps: int | None = None

    def __post_init__(self) -> None:
        if self.pack_vps is not None and (type(self.pack_vps) is not int or self.pack_vps not in (2, 4)):
            raise ValueError("pack_vps must be None, 2 or 4")


@dataclass(frozen=True)
class Projection:
    """Static XH2 resources, ABI and constants shared by W8 projection entries."""

    implementation: ClassVar[str] = "base"
    problem: LinearProblem
    schedule: LinearSchedule = LinearSchedule()
    weight: InitVar[WeightSpec | None] = field(default=None, kw_only=True)
    activation: str | None = field(default=None, kw_only=True)
    residual: bool = field(default=False, kw_only=True)
    layout: LinearLayout = field(init=False, repr=False, compare=False)
    weight_layout: WeightLayout = field(init=False, repr=False)

    def __post_init__(self, weight: WeightSpec | None) -> None:
        if not isinstance(self.problem, LinearProblem) or not isinstance(self.schedule, LinearSchedule):
            raise TypeError("expected a LinearProblem and a LinearSchedule")
        p = self.problem
        layout = LinearLayout(
            p.rows,
            p.in_features,
            p.out_features,
            activation=self.activation,
            residual=self.residual,
            drain_receiver=self.implementation == "base",
        )
        if weight is None:
            weight = WeightSpec.linear(p.in_features, p.out_features)
        if not isinstance(weight, WeightSpec):
            raise TypeError("Expected a WeightSpec for the Linear matrix")
        if weight.kind != "linear" or weight.shape != (p.out_features, p.in_features):
            raise ValueError("Linear weight kind or shape disagrees with the projection")
        object.__setattr__(self, "layout", layout)
        object.__setattr__(self, "weight_layout", WeightLayout.from_spec(weight))

    @property
    def name(self) -> str:
        return "linear"

    @property
    def execution(self) -> ExecutionPlan:
        return self.layout.execution

    def _ports(self) -> tuple[tuple[Port, Port], Port]:
        p = self.problem
        hidden = Port((1, p.rows, p.in_features), "256C", (1, 1, 256))
        result = Port((1, p.rows, p.out_features), "256C", (1, 1, 256))
        return (hidden, self.weight_layout.port), result

    def weighted_spec(
        self,
        *,
        name: str = "linear",
        weight_name: str = "weight",
        input_index: int = 0,
        residual_index: int | None = None,
    ) -> KernelSpecV2:
        """Describe the prepacked weight without reading the device source."""
        (hidden, weight), output = self._ports()
        in_idx, res_idx = _validate_linear_slots(
            self.residual,
            input_index,
            residual_index,
            in_features=self.problem.in_features,
            out_features=self.problem.out_features,
        )
        if not self.residual:
            inputs: tuple[Port, ...] = (hidden,)
        elif (in_idx, res_idx) == (0, 0):
            inputs = (hidden,)
        else:
            inputs = (hidden, output) if in_idx == 0 else (output, hidden)
        return KernelSpecV2(
            name=name,
            inputs=inputs,
            outputs=(output,),
            weights=((weight_name, weight),),
            weight_layouts=((weight_name, self.weight_layout.fingerprint),),
            lut_header=preset_table(self.activation)[1] if self.activation else None,
        )

    def _plan_for(self, spec: KernelSpec | KernelSpecV2, *, input_index: int = 0) -> KernelPlan:
        """Bind the physical projection to either a packed input or a named weight port."""
        weighted = isinstance(spec, KernelSpecV2)
        if not weighted:
            inputs = ("Hidden", "Weight")
        elif len(spec.inputs) == 1:
            inputs = ("Hidden",)
        else:
            inputs = ("Residual", "Hidden") if input_index else ("Hidden", "Residual")
        weights = {spec.weights[0][0]: "Weight"} if weighted else {}
        p = self.problem
        config = ConfigHeader.from_spec(
            spec,
            filename="linear_config_gen.h",
            namespace="tiiny::linear::gen",
            input_names=inputs,
            weight_names=weights,
            input_aliases={"Residual": "Hidden"} if self.residual and len(inputs) == 1 else None,
            constants=(
                ("unsigned", "Rows", f"{p.rows}u"),
                ("unsigned", "Columns", f"{p.columns_per_core}u"),
                ("unsigned", "Depth", f"{p.in_features}u"),
                ("unsigned", "Parts", f"{self.layout.row_parts}u"),
                ("unsigned", "WeightBytes", f"{self.layout.weight_bytes}u"),
            ),
            sm=self.layout.sm,
        )
        # This switch selects a device header before any C++ template can be instantiated.
        vps = self.schedule.pack_vps
        return KernelPlan(
            spec=spec,
            config=config,
            execution=self.execution,
            weight_layouts=((spec.weights[0][0], self.weight_layout),) if weighted else (),
            variant=self.variant,
            defines=(("TIINY_PACK_VPS", str(vps)),) if vps else (),
        )

    @property
    def variant(self) -> str:
        pack = f"pack_vp{self.schedule.pack_vps}" if self.schedule.pack_vps else "sdk_pack"
        if self.implementation == "base":
            name = f"base_{pack}_{self.activation}" if self.activation else f"base_{pack}"
            return f"{name}_residual" if self.residual else name
        return pack


@dataclass(frozen=True)
class LinearOp(Projection, PlannedKernelOp):
    """Existing hand-scheduled entry with an FP16 staging area sized for 512 rows."""

    implementation: ClassVar[str] = "stream_gemm_w8"

    def __post_init__(self, weight: WeightSpec | None) -> None:
        if isinstance(self.problem, LinearProblem) and self.problem.rows != 512:
            raise ValueError("stream_gemm_w8 requires 512 rows")
        if self.activation is not None or self.residual:
            raise ValueError("stream_gemm_w8 cannot fuse an activation or residual, use base or auto")
        super().__post_init__(weight)
        _ = self.plan

    def build_plan(self) -> KernelPlan:
        inputs, output = self._ports()
        return self._plan_for(KernelSpec(self.name, inputs, output))

    def build_weighted(self, *, name: str = "linear", weight_name: str = "weight") -> Kernel:
        """Build the named-weight ABI directly so slots and header match the final ports."""
        spec = self.weighted_spec(name=name, weight_name=weight_name)
        return self._plan_for(spec).from_file(_ROOT / "csrc/linear.cpp", op_kind="linear")

    def build(self) -> Kernel:
        return self.from_file(_ROOT / "csrc/linear.cpp", op_kind="linear")


def linear_512(in_features: int, out_features: int, *, pack_vps: int | None = None) -> Kernel:
    """Bias-free 512-row GEMM. Both dimensions are global, before sharding."""
    return LinearOp(LinearProblem(512, in_features, out_features), LinearSchedule(pack_vps)).build()
