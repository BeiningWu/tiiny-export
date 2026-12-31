"""Standalone Qwen4 MoE for one or several decode rows."""

from dataclasses import dataclass, field
from typing import Literal, get_args

from ...kernel_op import KernelPlan
from ...recipe import Kernel
from ...weights import SSFP
from .layout import HIDDEN, INTERMEDIATE, decode_layout
from .plan import MoEOp, routed_plan
from .tables import packed_tables


# One remote FP16 partial and both halves of the shared G32E8 product.
_ROW_BYTES = HIDDEN * 2 + INTERMEDIATE
SharedSchedule = Literal["baseline", "prefetch", "overlap"]
RouteSchedule = Literal["baseline", "unique"]


@dataclass(frozen=True)
class SmallBatchMoEOp(MoEOp):
    """Evaluate T1 routing independently per row and share weights across matching routes.

    The FP16 ports are hidden [1,T,2048] and router logits [1,T,384] (256 routed,
    one shared, 127 unused). The output has the hidden shape, before residual add.
    By default the six layer weights have the same ABI as PrefillMoEOp(256).
    Set wb_order=True to share the grouped prefill Down packing and pipeline its
    projections. For one row, each core also computes two shared Down blocks.
    Set prefetch=False to use the same tables without pipelining.
    With pipelining enabled, shared_schedule="prefetch" loads shared weights during
    routing and "overlap" also overlaps the shared projections with routing.
    At T2, T4 and T8, route_schedule="unique" assigns every active expert to
    one core per batch. Top-K and probabilities stay fixed. This can change
    the grouping of FP16 partial sums and therefore the rounding.
    """

    rows: int
    wb_order: bool = False
    prefetch: bool = True
    routed_quant: SSFP = field(default=SSFP(4), kw_only=True)
    shared_quant: SSFP = field(default=SSFP(8), kw_only=True)
    shared_schedule: SharedSchedule = field(default="baseline", kw_only=True)
    route_schedule: RouteSchedule = field(default="baseline", kw_only=True)

    SHARED_SCHEDULES = get_args(SharedSchedule)
    ROUTE_SCHEDULES = get_args(RouteSchedule)

    @property
    def name(self) -> str:
        return "moe_small_batch"

    @classmethod
    def check_schedule(cls, *, wb_order: bool, prefetch: bool, shared_schedule: SharedSchedule) -> None:
        """Validate the package-wide switches without constructing a row-specific plan."""
        if type(wb_order) is not bool:
            raise ValueError("Expected boolean wb_order")
        if type(prefetch) is not bool:
            raise ValueError("Expected boolean prefetch")
        if type(shared_schedule) is not str or shared_schedule not in cls.SHARED_SCHEDULES:
            raise ValueError("Expected shared_schedule to be baseline, prefetch or overlap")
        if shared_schedule != "baseline" and not (wb_order and prefetch):
            raise ValueError("Early shared schedules require wb_order=True and prefetch=True")

    def build_plan(self) -> KernelPlan:
        if type(self.rows) is not int or self.rows not in (1, 2, 4, 8, 16):
            raise ValueError("Expected 1, 2, 4, 8 or 16 decode rows")
        self.check_schedule(wb_order=self.wb_order, prefetch=self.prefetch, shared_schedule=self.shared_schedule)
        prefetch = self.wb_order and self.prefetch
        if type(self.route_schedule) is not str or self.route_schedule not in self.ROUTE_SCHEDULES:
            raise ValueError("Expected route_schedule to be baseline or unique")
        unique = self.route_schedule == "unique"
        if unique and not (prefetch and self.rows in (2, 4, 8)):
            raise ValueError("Unique routing requires 2, 4 or 8 rows, wb_order=True and prefetch=True")
        early = self.shared_schedule != "baseline"
        paired_down = prefetch and self.rows == 1
        variant = "small_batch_wb" if self.wb_order else "small_batch"
        if prefetch:
            variant += "_prefetch"
        if unique:
            variant += "_unique"
        if early:
            variant += f"_shared_{self.shared_schedule}"
        return routed_plan(
            self.name,
            self.rows,
            decode_layout(
                self.rows,
                self.wb_order,
                prefetch=prefetch,
                paired_down=paired_down,
                shared_schedule=self.shared_schedule,
            ),
            filename="small_batch_config_gen.h",
            variant=variant,
            wb_order=self.wb_order,
            routed_quant=self.routed_quant,
            shared_quant=self.shared_quant,
            workspace_bytes=self.rows * _ROW_BYTES,
            constants=(
                ("bool", "Prefetch", str(prefetch).lower()),
                ("bool", "PairedDown", str(paired_down).lower()),
                ("bool", "UniqueRoutes", str(unique).lower()),
                ("bool", "SharedPrefetch", str(early).lower()),
                ("bool", "SharedOverlap", str(self.shared_schedule == "overlap").lower()),
            ),
        )

    def build(self) -> Kernel:
        return self._entry("small_batch.cpp", packed_tables()[0], check_rvv=True)
