"""Source and precompiled operators for XH2 Tiiny IR ExternalStage graphs."""

from importlib import import_module
from typing import TYPE_CHECKING

from . import core, xh2
from .compiler import (
    FfnSchedule,
    Plan,
    ProjectionSchedule,
    RowSchedule,
    RvvSchedule,
    Schedule,
    ScheduleError,
    VpPipelineSchedule,
    kernel,
)
from .evaluation.benchmark import Benchmark, Protocol
from .evaluation.trial import Trial
from .kernel_op import KernelOp, KernelPlan, PlannedKernelOp
from .recipe import Kernel, TranslationUnit
from .spec import KernelSpec, KernelSpecV2, Port
from .study import Proposal, Study
from .task import AllClose, Bitwise, CosineL2, Implementation, Task, Tensor
from .weights import SSFP, WeightSpec
from .xh2.craft import Registry, bind_graph, replace_component
from .xh2.sequence import scan


if TYPE_CHECKING:
    from . import ops
    from .autotune import TuningStudy
    from .ops import add


def __getattr__(name: str):
    """Keep the catalog and deprecated tuning workflow out of the common study path."""
    if name == "TuningStudy":
        from .autotune import TuningStudy

        globals()[name] = TuningStudy
        return TuningStudy
    if name in {"ops", "add"}:
        catalog = import_module(".ops", __name__)
        value = catalog if name == "ops" else catalog.add
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "AllClose",
    "Benchmark",
    "Bitwise",
    "CosineL2",
    "FfnSchedule",
    "Implementation",
    "Kernel",
    "KernelOp",
    "KernelPlan",
    "KernelSpec",
    "KernelSpecV2",
    "Plan",
    "PlannedKernelOp",
    "Port",
    "ProjectionSchedule",
    "Proposal",
    "Protocol",
    "Registry",
    "RowSchedule",
    "RvvSchedule",
    "SSFP",
    "Schedule",
    "ScheduleError",
    "Study",
    "Task",
    "Tensor",
    "TranslationUnit",
    "Trial",
    "TuningStudy",
    "VpPipelineSchedule",
    "WeightSpec",
    "add",
    "bind_graph",
    "core",
    "kernel",
    "ops",
    "replace_component",
    "scan",
    "xh2",
]
