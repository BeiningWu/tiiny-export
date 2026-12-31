"""Standalone FP16 SwiGLU on two XH2 cores. The linear projections stay outside."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from ...kernel_op import KernelPlan, PlannedKernelOp
from ...recipe import Kernel
from ...spec import KernelSpec, Port
from ...xh2.config_gen import ConfigHeader
from .activation_plan import activation_plan
from .activations import ACTIVATIONS as ACTIVATIONS
from .activations import ActivationTable as ActivationTable
from .activations import resolve_activation as resolve_activation


_ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class SwiGLUOp(PlannedKernelOp):
    """Standalone two-core FP16 gated FFN activation taking contiguous (gate, up) tensors."""

    rows: int
    width: int = 14336
    activation: str | ActivationTable = "silu"

    @property
    def name(self) -> str:
        return "swiglu"

    @cached_property
    def _table(self) -> tuple[str, bytes, dict]:
        # Custom activation callables must generate the descriptor and bytes together.
        return resolve_activation(self.activation)

    def build_plan(self) -> KernelPlan:
        if (
            type(self.rows) is not int
            or type(self.width) is not int
            or self.rows <= 0
            or self.width <= 0
            or self.width % 128
        ):
            raise ValueError("SwiGLU requires positive dimensions and a width divisible by 128")
        act_name, _, descriptor = self._table
        blocks, stripe, sm, execution = activation_plan(self.rows, self.width)
        port = Port((1, self.rows, self.width), "128C", (1, 1, 128))
        spec = KernelSpec(self.name, (port, port), port, lut_header=descriptor)
        config = ConfigHeader.from_spec(
            spec,
            filename="swiglu_config_gen.h",
            namespace="tiiny::swiglu::gen",
            input_names=("Gate", "Up"),
            sm=sm,
            constants=(("unsigned", "Blocks", f"{blocks}u"), ("unsigned", "StripeBytes", f"{stripe}u")),
        )
        variant = "nl_vp4" if act_name == "silu" else f"{act_name}_nl_vp4"
        return KernelPlan(spec, config=config, execution=execution, variant=variant)

    def build(self) -> Kernel:
        return self.from_file(_ROOT / "csrc" / "swiglu.cpp", lut=self._table[1], op_kind=self.name)


def swiglu(rows: int, width: int = 14336, activation: str | ActivationTable = "silu") -> Kernel:
    """Take two contiguous (1, rows, width) tensors in gate, up order."""
    return SwiGLUOp(rows, width, activation=activation).build()


from .w4 import GenericW4MlpOp as GenericW4MlpOp  # noqa: E402
from .w4 import W4MlpProblem as W4MlpProblem  # noqa: E402
from .w4 import W4MlpSchedule as W4MlpSchedule  # noqa: E402
