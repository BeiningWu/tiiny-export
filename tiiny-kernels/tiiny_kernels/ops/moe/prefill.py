"""Dual-core Qwen4 MoE prefill with explicit FP16 activations and router logits."""

from dataclasses import dataclass, field

from ...kernel_op import KernelPlan
from ...recipe import Kernel
from ...weights import SSFP
from ...xh2.linear import CORES
from .layout import EXPERTS, HIDDEN, STRIPE, prefill_layout
from .plan import MoEOp, routed_plan
from .tables import packed_tables


# Per-core FP16 partials, packed input, expert probabilities and shared gate.
_STRIPE_BYTES = STRIPE * (CORES * HIDDEN * 2 + HIDDEN + EXPERTS * 2 + 2)


@dataclass(frozen=True)
class PrefillMoEOp(MoEOp):
    """Route and mix experts without adding a residual.

    Routed and shared projections independently support SSFP4 or SSFP8.

    Each row has 2048 hidden channels and 384 logits (256 experts, one shared gate,
    then padding). By default all 256-row stripes share one dispatch group.
    Up to eight stripes fit one routed dispatch window. A group of sixteen uses two
    eight-stripe windows and moves up to 64 rows per expert and K class forward.
    The grouped schedule reuses the unused half of each reduced stripe's
    workspace, batches probability scaling, transposes Gate/Up scale blocks
    together and keeps the Top-8 mask in tile memory. It processes the entire bucket
    with the routed Down table in tile-local weight-buffer order. At T256 and T4096
    it also overlaps the next weight load with TE. At T256, schedule="wb_order"
    uses those same tables with baseline dispatch. Grouped T256 with routed W4
    scans one active expert ahead. It starts the next Gate mantissa load after
    issuing the third Down block, overlaps the scale loads with the current MAC,
    then rejoins all four tiles before the next Gate reuses the other two slots.
    Up to eight rows use paired Gate and Up scales. Longer queues rotate the
    three weight slots through Split-K Gate, Up and Down. With W4 shared experts,
    grouped T256 also keeps routed sums and the packed input in SM, splits Down
    by channel across cores and writes back one half-stripe per core.

    For W4 routed and shared tables only, T256 schedule="balanced" also splits
    the expert IDs at a runtime work estimate. The selected experts, scores and
    K rules are identical to grouped. The FP16 sum can round differently when
    a token's experts move between the two core-local partials.
    """

    rows: int
    stripes: int | None = None
    schedule: str = "baseline"
    routed_quant: SSFP = field(default=SSFP(4), kw_only=True)
    shared_quant: SSFP = field(default=SSFP(8), kw_only=True)

    @property
    def name(self) -> str:
        return "moe_prefill"

    def __post_init__(self) -> None:
        if type(self.rows) is not int or self.rows not in (256, 512, 1024, 2048, 4096):
            raise ValueError("Expected 256, 512, 1024, 2048 or 4096 prefill rows")
        if self.stripes is None:
            object.__setattr__(self, "stripes", self.rows // STRIPE)
        super().__post_init__()

    def build_plan(self) -> KernelPlan:
        if type(self.stripes) is not int or self.stripes not in (1, 2, 4, 8, 16) or self.rows % (STRIPE * self.stripes):
            raise ValueError("Expected groups of 1, 2, 4, 8 or 16 whole stripes dividing the input")

        if type(self.schedule) is not str or self.schedule not in ("baseline", "grouped", "balanced", "wb_order"):
            raise ValueError("Expected baseline, grouped, balanced or wb_order prefill schedule")
        if self.schedule == "wb_order" and self.rows != STRIPE:
            raise ValueError("The wb_order prefill schedule requires 256 rows")
        if self.schedule == "grouped" and self.stripes * STRIPE != self.rows:
            raise ValueError("The grouped prefill schedule requires one full bucket of 1, 2, 4, 8 or 16 stripes")

        grouped = self.schedule in ("grouped", "balanced")
        balanced = self.schedule == "balanced"
        wb_order = self.schedule != "baseline"
        dual_fields = grouped and self.rows == STRIPE and self.routed_quant == SSFP(4)
        retain = dual_fields and self.shared_quant == SSFP(4)
        if balanced and not retain:
            raise ValueError("The balanced prefill schedule requires T256 and W4 routed and shared experts")
        return routed_plan(
            self.name,
            self.rows,
            prefill_layout(
                self.stripes,
                grouped=grouped,
                wb_order=wb_order,
                dual_fields=dual_fields,
                retain=retain,
                balanced=balanced,
            ),
            filename="prefill_config_gen.h",
            variant="prefill" if self.schedule == "baseline" else f"prefill_{self.schedule}",
            wb_order=wb_order,
            routed_quant=self.routed_quant,
            shared_quant=self.shared_quant,
            workspace_bytes=self.stripes * _STRIPE_BYTES,
            constants=(
                ("unsigned", "Stripes", f"{self.stripes}u"),
                ("bool", "Grouped", str(grouped).lower()),
                ("bool", "Balanced", str(balanced).lower()),
            ),
        )

    def build(self) -> Kernel:
        return self._entry("prefill.cpp", packed_tables()[0], check_rvv=True)
