"""Commit GDN output tensors into per-layer input views."""

from dataclasses import dataclass

from ...kernel_op import KernelPlan, PlannedKernelOp
from ...recipe import Kernel
from ...spec import KernelSpec, Port
from ...xh2.config_gen import ConfigHeader
from .common import CONV_HISTORY, CSRC, STATE
from .layout import HISTORY_BYTES, STATE_BYTES, WIDTH, commit_layout


@dataclass(frozen=True)
class GatedDeltaCommitOp(PlannedKernelOp):
    """Copy new convolution rows and optionally the recurrent state into mutable GM ports.

    Input pairs are (source, destination) in that order. Return a copy of the first
    128 convolution channels. Destination spans must be disjoint from each other.
    """

    recurrent: bool

    @property
    def name(self) -> str:
        return "gdr_commit" if self.recurrent else "gdr_commit_conv"

    def build_plan(self) -> KernelPlan:
        if type(self.recurrent) is not bool:
            raise ValueError("recurrent must be a boolean")
        inputs = (CONV_HISTORY, CONV_HISTORY)
        names = ("NextHistory", "History")
        if self.recurrent:
            inputs += (STATE, STATE)
            names += ("NextState", "State")
        spec = KernelSpec(
            self.name, inputs, Port((WIDTH,), "128C", (128,)), writable_inputs=(1, 3) if self.recurrent else (1,)
        )
        config = ConfigHeader.from_spec(
            spec,
            filename="gdr_commit_config_gen.h",
            namespace="tiiny::gdr::gen",
            input_names=names,
            constants=(
                ("bool", "Recurrent", str(self.recurrent).lower()),
                ("unsigned", "HistoryBytes", f"{HISTORY_BYTES}u"),
                ("unsigned", "StateBytes", f"{STATE_BYTES}u"),
            ),
            sm=commit_layout(self.recurrent),
        )
        return KernelPlan(spec, config=config)

    def build(self) -> Kernel:
        return self.from_file(CSRC / "gdr_commit.cpp", op_kind="recurrent", rv0_safe=True)
