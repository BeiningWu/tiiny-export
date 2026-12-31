"""One routed expert with an explicit input/output boundary."""

from dataclasses import dataclass, field

from ...kernel_op import KernelPlan
from ...recipe import Kernel
from ...spec import KernelSpecV2, Port
from ...weights import SSFP
from ...xh2.weights import WeightLayout
from ..ffn.silu_table import lookup_table
from .layout import EXPERTS, HIDDEN, STRIPE, expert_layout
from .plan import MoEOp, expert_plan


@dataclass(frozen=True)
class ExpertOp(MoEOp):
    """Project 1–256 rows. Use full_k only to merge groups of at most eight rows into 1–128 rows."""

    rows: int
    expert_id: int
    full_k: bool = False
    routed_quant: SSFP = field(default=SSFP(4), kw_only=True)

    @property
    def name(self) -> str:
        return "expert"

    def build_plan(self) -> KernelPlan:
        if (
            type(self.full_k) is not bool
            or type(self.rows) is not int
            or not 1 <= self.rows <= (128 if self.full_k else STRIPE)
        ):
            raise ValueError("Expected 1–256 rows or 1–128 rows for merged full-K experts")
        if type(self.expert_id) is not int or not 0 <= self.expert_id < EXPERTS:
            raise ValueError(f"Expected an expert ID in [0, {EXPERTS})")
        if not isinstance(self.routed_quant, SSFP) or self.routed_quant.bits not in (4, 8):
            raise ValueError("ExpertOp requires SSFP(4) or SSFP(8) for routed_quant")

        data = Port((1, self.rows, HIDDEN), "128C", (1, 1, 128))
        layouts = tuple(WeightLayout.expert(role, quant=self.routed_quant) for role in ("gate", "up", "down"))
        _, descriptor = lookup_table()
        spec = KernelSpecV2(
            name=self.name,
            ncore=1,
            inputs=(data,),
            outputs=(data,),
            weights=tuple((w.role, w.port) for w in layouts),
            weight_layouts=tuple((w.role, w.fingerprint) for w in layouts),
            lut_header=descriptor,
        )
        return expert_plan(
            spec,
            layouts,
            expert_layout(self.rows),
            filename="expert_config_gen.h",
            variant="full_k" if self.full_k else ("small" if self.rows <= 16 else "large"),
            constants=(
                ("unsigned", "ExpertId", f"{self.expert_id}u"),
                ("bool", "FullK", str(self.full_k).lower()),
            ),
        )

    def build(self) -> Kernel:
        return self._entry("small.cpp", lookup_table()[0])


@dataclass(frozen=True)
class SmallExpertOp(ExpertOp):
    """Original 1–16 row projection, with native reduction at the 8/9 boundary."""

    full_k: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        if type(self.rows) is not int or not 1 <= self.rows <= 16:
            raise ValueError("SmallExpertOp requires 1–16 rows")
        super().__post_init__()

    @property
    def name(self) -> str:
        return "small_expert"
