"""Registered FFN operators. All entries share the projection layout and schedule verifier."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import product
from pathlib import Path

from ....kernel_op import KernelPlan, PlannedKernelOp
from ....recipe import Kernel
from ....spec import KernelSpec, KernelSpecV2, Port
from ....xh2.execution import ExecutionPlan
from ....xh2.resources import SmLayout
from ....xh2.weights import WeightLayout
from ..activations import ActivationTable, resolve_activation
from .execution import plan_ffn
from .plan import (
    FusedSwiGLUProblem,
    FusedSwiGLUSchedule,
    ffn_config,
    ffn_layout,
    ffn_weight_layouts,
    modulated_layout,
    modulation_constants,
    post_layout,
    variant,
)


_CSRC = Path(__file__).resolve().parent / "csrc"
_FFN_WEIGHTS = ("GateWeight", "UpWeight", "DownWeight")
_DEFAULT_NAMES = ("gate", "up", "down")


@dataclass(frozen=True)
class FusedSwiGLUOp(PlannedKernelOp):
    """Two-core fused FFN. Set weight_names to expose three LayerBinding ports."""

    problem: FusedSwiGLUProblem
    schedule: FusedSwiGLUSchedule
    weight_names: tuple[str, str, str] | None = field(default=None, kw_only=True)

    @property
    def name(self) -> str:
        return "fused_swiglu"

    @property
    def variant(self) -> str:
        return variant(self.problem, self.schedule)

    def build_plan(self) -> KernelPlan:
        p, s = self.problem, self.schedule
        sm = ffn_layout(p, s)
        return self._plan_for(sm, plan_ffn(p, s, sm), self.weight_names)

    def _plan_for(
        self,
        sm: SmLayout,
        execution: ExecutionPlan,
        weight_names: tuple[str, str, str] | None,
    ) -> KernelPlan:
        p = self.problem
        _, _, descriptor = resolve_activation(p.activation)
        hidden = Port((1, p.rows, p.hidden_size), "256C", (1, 1, 256))
        split = weight_names is not None
        if split:
            layouts = self.weight_layouts_for(weight_names)
            spec = KernelSpecV2(
                name=self.name,
                inputs=(hidden,),
                outputs=(hidden,),
                weights=tuple((role, layout.port) for role, layout in layouts),
                weight_layouts=tuple((role, layout.fingerprint) for role, layout in layouts),
                lut_header=descriptor,
            )
        else:
            layouts = ()
            packed = Port((1, 1, p.weight_size), "256C", (1, 1, 256), "int8")
            spec = KernelSpec(self.name, (hidden, packed), hidden, lut_header=descriptor)
        header = ffn_config(
            self.problem,
            self.schedule,
            spec,
            sm,
            filename="fused_swiglu_config_gen.h",
            struct_name="FusedSwiGLUConfig",
            inputs=("Hidden",) if split else ("Hidden", "GateWeight"),
            weights=_FFN_WEIGHTS if split else (),
            constants=(("bool", "SplitWeights", "true" if split else "false"),),
        )
        vps = self.schedule.pack_vps
        return KernelPlan(
            spec,
            execution=execution,
            config=header,
            weight_layouts=layouts,
            variant=self.variant,
            defines=(("TIINY_PACK_VPS", str(vps)),) if vps else (),
        )

    def weight_layouts_for(
        self, weight_names: tuple[str, str, str] = _DEFAULT_NAMES
    ) -> tuple[tuple[str, WeightLayout], ...]:
        return ffn_weight_layouts(self.problem, weight_names)

    @property
    def weight_layouts(self) -> tuple[tuple[str, WeightLayout], ...]:
        """Keep split packers available to callers of the packed-input ABI."""
        return self.plan.weight_layouts if self.weight_names is not None else self.weight_layouts_for()

    def _weighted_plan(self, weight_names: tuple[str, str, str] | None) -> KernelPlan:
        names = weight_names if weight_names is not None else self.weight_names
        if names is None:
            names = _DEFAULT_NAMES
        if names == self.weight_names:
            return self.plan
        return self._plan_for(self.sm_layout, self.execution, names)

    def weighted_spec(
        self,
        *,
        name: str = "fused_swiglu",
        weight_names: tuple[str, str, str] | None = None,
    ) -> KernelSpecV2:
        """Describe the split ABI without reading the device source."""
        spec = self._weighted_plan(weight_names).spec
        return spec if name == spec.name else replace(spec, name=name)

    def build_weighted(
        self,
        *,
        name: str = "fused_swiglu",
        weight_names: tuple[str, str, str] | None = None,
    ) -> Kernel:
        """Reuse the same physical plan with named ports for LayerBinding."""
        return self._build(self._weighted_plan(weight_names), name)

    def build(self, *, name: str | None = None) -> Kernel:
        return self._build(self.plan, name)

    def _build(self, plan: KernelPlan, name: str | None) -> Kernel:
        _, lut, _ = resolve_activation(self.problem.activation)
        return plan.from_file(_CSRC / "fused_swiglu.cpp", name=name, lut=lut, op_kind=self.name)


@dataclass(frozen=True)
class ModulatedFusedSwiGLUOp(PlannedKernelOp):
    """Fused 1024-row RMSNorm + AdaLN(scale, shift) + FusedSwiGLU + Residual*Gate."""

    problem: FusedSwiGLUProblem
    schedule: FusedSwiGLUSchedule
    eps: float
    mod_rows: int = 4
    group_tokens: int = 64

    @property
    def name(self) -> str:
        return "modulated_fused_swiglu"

    def build_plan(self) -> KernelPlan:
        p, s = self.problem, self.schedule
        sm = modulated_layout(p, s, self.eps, self.mod_rows, self.group_tokens)
        _, _, descriptor = resolve_activation(p.activation)
        hidden = Port((1, p.rows, p.hidden_size), "256C", (1, 1, 256))
        rows_port = Port((64,), "64C", (64,), "int32")
        mod_port = Port((self.mod_rows, p.hidden_size), "128C", (1, 128))
        norm_port = Port((p.hidden_size,), "128C", (128,))
        layouts = ffn_weight_layouts(p)
        spec = KernelSpecV2(
            name=self.name,
            inputs=(hidden, rows_port, mod_port, mod_port, mod_port),
            outputs=(hidden,),
            weights=(("norm_weight", norm_port), *((role, layout.port) for role, layout in layouts)),
            weight_layouts=tuple((role, layout.fingerprint) for role, layout in layouts),
            lut_header=descriptor,
        )

        header = ffn_config(
            p,
            s,
            spec,
            sm,
            filename="modulated_swiglu_config_gen.h",
            struct_name="ModulatedSwiGLUConfig",
            inputs=("Hidden", "Rows", "Shift", "Scale", "Gate"),
            weights=("NormWeight", *_FFN_WEIGHTS),
            constants=modulation_constants(self.mod_rows, self.group_tokens, self.eps),
        )
        execution = plan_ffn(
            p, s, sm, scope="modulated_fused_swiglu.project_store.tile3", group_tokens=self.group_tokens
        )
        return KernelPlan(spec, config=header, weight_layouts=layouts, execution=execution, variant=variant(p, s))

    def build(self, *, name: str | None = None) -> Kernel:
        _, lut, _ = resolve_activation(self.problem.activation)
        return self.from_file(_CSRC / "modulated_swiglu.cpp", name=name, lut=lut, op_kind=self.name)


@dataclass(frozen=True)
class PostAttentionOp(PlannedKernelOp):
    """Full 1024-row PostAttention subgraph with an in-kernel active-window loop."""

    problem: FusedSwiGLUProblem
    schedule: FusedSwiGLUSchedule
    eps: float
    capacity: int
    heads: int = 56
    head_dim: int = 128
    mod_rows: int = 4
    group_tokens: int = 64

    def build_plan(self) -> KernelPlan:
        p, s = self.problem, self.schedule
        ffn = modulated_layout(p, s, self.eps, self.mod_rows, self.group_tokens)
        if type(self.capacity) is not int or self.capacity <= 0 or self.capacity % p.rows:
            raise ValueError("capacity must be a positive multiple of rows")
        if self.capacity >= 1 << 31:
            raise ValueError("capacity must fit the signed int32 active token count")
        if type(self.head_dim) is not int or self.head_dim != 128:
            raise ValueError("PostAttentionOp requires head_dim == 128")
        if type(self.heads) is not int or self.heads <= 0 or self.heads % 2:
            raise ValueError("PostAttentionOp requires a positive even head count")
        attn_dim = self.heads * self.head_dim
        if attn_dim % 1024:
            raise ValueError("PostAttentionOp requires heads * head_dim divisible by 1024")
        sm = post_layout(p, ffn, heads=self.heads, head_dim=self.head_dim, mod_rows=self.mod_rows)
        layouts = self._weight_layouts()
        by_name = dict(layouts)
        spec = self._make_spec(by_name)
        header = ffn_config(
            p,
            s,
            spec,
            sm,
            filename="post_attention_config_gen.h",
            struct_name="PostAttentionConfig",
            inputs=("Hidden", "Attended", "Rows", "AttnGate", "Shift", "Scale", "Gate", "Active"),
            weights=("ToOut", "NormWeight", *_FFN_WEIGHTS),
            constants=(
                *modulation_constants(self.mod_rows, self.group_tokens, self.eps),
                ("unsigned", "Capacity", f"{self.capacity}u"),
                ("unsigned", "Heads", f"{self.heads}u"),
                ("unsigned", "HeadDim", f"{self.head_dim}u"),
                ("unsigned", "ToOutWeightBytes", f"{by_name['to_out'].nbytes}u"),
            ),
            sm_constants=(("unsigned", "TotalArenaEnd", f"{sm.end('AttnGateAddr')}u"),),
        )
        execution = plan_ffn(
            p, s, sm, scope="post_attention.ffn_window.project_store.tile3", group_tokens=self.group_tokens
        )
        return KernelPlan(spec, config=header, weight_layouts=layouts, execution=execution, variant=variant(p, s))

    @property
    def name(self) -> str:
        return "post_attention"

    def _weight_layouts(self) -> tuple[tuple[str, WeightLayout], ...]:
        p = self.problem
        attn_dim = self.heads * self.head_dim
        to_out = (
            WeightLayout.linear_padded(attn_dim, p.hidden_size)
            if p.hidden_size % 512 == 256
            else WeightLayout.linear(attn_dim, p.hidden_size)
        )
        return (("to_out", to_out), *ffn_weight_layouts(p))

    def _make_spec(self, layouts: dict[str, WeightLayout]) -> KernelSpecV2:
        p = self.problem
        _, _, descriptor = resolve_activation(p.activation)
        hidden = Port((1, self.capacity, p.hidden_size), "256C", (1, 1, 256))
        attended = Port((1, self.heads, self.capacity, self.head_dim), "128C", (1, 1, 1, 128))
        rows_port = Port((self.capacity // p.rows * 64,), "64C", (64,), "int32")
        mod_port = Port((self.mod_rows, p.hidden_size), "128C", (1, 128))
        active_port = Port((1,), "64C", (64,), "int32")
        norm_port = Port((p.hidden_size,), "128C", (128,))
        return KernelSpecV2(
            name=self.name,
            inputs=(hidden, attended, rows_port, mod_port, mod_port, mod_port, mod_port, active_port),
            outputs=(hidden,),
            weights=(
                ("to_out", layouts["to_out"].port),
                ("norm_weight", norm_port),
                ("gate", layouts["gate"].port),
                ("up", layouts["up"].port),
                ("down", layouts["down"].port),
            ),
            weight_layouts=tuple((role, layouts[role].fingerprint) for role in ("to_out", "gate", "up", "down")),
            lut_header=descriptor,
        )

    def build(self, *, name: str | None = None) -> Kernel:
        _, lut, _ = resolve_activation(self.problem.activation)
        return self.from_file(_CSRC / "post_attention.cpp", name=name, lut=lut, op_kind="post_attention")


def _divisors_256(limit: int) -> tuple[int, ...]:
    return tuple(n for n in range(limit, 0, -256) if limit % n == 0)


def default_ffn_schedule(
    problem: FusedSwiGLUProblem,
    *,
    stripe: int | None = None,
    gate_parts: int | None = None,
    down_parts: int | None = None,
    exchange: str = "SM",
    prefetch: str | None = None,
    slots: str | None = None,
    pack_vps: int | None = None,
    down_stripe: int | None = None,
) -> FusedSwiGLUSchedule:
    """Select the first valid FusedSwiGLUSchedule honoring any explicit overrides."""
    stripes = (stripe,) if stripe is not None else _divisors_256(problem.shard)
    down_stripes = (down_stripe,) if down_stripe is not None else _divisors_256(problem.hidden_size)
    prefetches = (prefetch,) if prefetch is not None else ("BeforePack", "BeforeGather", "AfterGather")
    if slots is not None:
        slot_choices: tuple[str, ...] = (slots,)
    else:
        slot_choices = ("Reuse", "Reset", "Separate") if problem.shard % 1024 == 0 else ("Reset", "Separate")
    gate_choices = (gate_parts,) if gate_parts is not None else (2, 4, 8)
    down_choices = (down_parts,) if down_parts is not None else (2, 4, 8)
    last_error: ValueError | None = None
    # Product order is the tie-breaker when multiple schedules fit.
    for point, policy, down_width, width, gate_split, down_split in product(
        prefetches, slot_choices, down_stripes, stripes, gate_choices, down_choices
    ):
        if down_width != problem.hidden_size and exchange != "SM":
            continue
        candidate = FusedSwiGLUSchedule(
            stripe=width,
            gate_parts=gate_split,
            down_parts=down_split,
            exchange=exchange,
            prefetch=point,
            slots=policy,
            pack_vps=pack_vps,
            down_stripe=down_width if down_width != problem.hidden_size else None,
        )
        try:
            FusedSwiGLUOp(problem, candidate)
        except ValueError as exc:
            last_error = exc
            continue
        return candidate
    if last_error is not None:
        raise last_error
    raise ValueError("No valid FusedSwiGLUSchedule found for problem")


def fused_swiglu(
    *,
    rows: int,
    hidden_size: int,
    intermediate_size: int,
    stripe: int,
    gate_parts: int,
    down_parts: int,
    exchange: str,
    prefetch: str,
    slots: str,
    pack_vps: int | None = None,
    down_stripe: int | None = None,
    activation: str | ActivationTable = "silu",
) -> Kernel:
    """Build Gate, Up, activation LUT, product and Down from a static two-core schedule."""
    problem = FusedSwiGLUProblem(
        rows=rows, hidden_size=hidden_size, intermediate_size=intermediate_size, activation=activation
    )
    schedule = FusedSwiGLUSchedule(
        stripe=stripe,
        gate_parts=gate_parts,
        down_parts=down_parts,
        exchange=exchange,
        prefetch=prefetch,
        slots=slots,
        pack_vps=pack_vps,
        down_stripe=down_stripe,
    )
    return FusedSwiGLUOp(problem, schedule).build()
