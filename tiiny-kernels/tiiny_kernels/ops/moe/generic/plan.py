"""Problem, schedule, SM layout and config header planning for parameterized W4 MoE."""

from __future__ import annotations

from dataclasses import dataclass

from ....kernel_op import KernelPlan
from ....spec import KernelSpecV2, Port
from ....weights import SSFP
from ....xh2.config_gen import ConfigHeader
from ....xh2.linear import RING_SLOTS, SLOT_BYTES, TILES_PER_CORE, validate_w4_hidden_size, validate_w4_projection
from ....xh2.lut import preset_table
from ....xh2.resources import SM_LIMIT, SmAllocation, SmLayout, sm_sequence
from ....xh2.weights import WeightLayout


_MAX_STRIPE = 256
_MAX_TOPK = 56
_SUPPORTED_ACTIVATIONS = frozenset(("silu", "gelu_tanh", "gelu", "gelu_exact", "relu", "sigmoid", "tanh"))
_PARAMS_TAIL_BYTES = 256  # Extra slack for 16-group circular scale reads on the final block.
_SCALE_TAIL_BYTES = 128
_PARTIAL_BYTES_PER_ROW = 256  # 64 FP32 accumulators (16 SM words) per row per tile.
_ROUTED_TOPK_LANES = 32
_TOPK_SCRATCH_BYTES = 2 * _ROUTED_TOPK_LANES * 2  # FP16 values and uint16 indices, one line each.
_ALIGN = 64


def _align_up(value: int, align: int = _ALIGN) -> int:
    return (value + align - 1) // align * align


@dataclass(frozen=True)
class MoEProblem:
    """Logical geometry and routing contract for a bias-free W4 routed MoE block."""

    rows: int
    hidden_size: int
    intermediate_size: int
    num_experts: int
    top_k: int = 8
    activation: str = "silu"
    norm_topk_prob: bool = True
    expert_scale: bool = False
    add_residual: bool = False
    gemma4_post_moe: bool = False
    rms_norm_eps: float = 1e-6
    weight_bits: int = 4

    def __post_init__(self) -> None:
        if type(self.rows) is not int or not 1 <= self.rows <= _MAX_STRIPE:
            raise ValueError(f"rows must be an integer in [1, {_MAX_STRIPE}], got {self.rows!r}")
        validate_w4_hidden_size(self.hidden_size)
        if type(self.intermediate_size) is not int or self.intermediate_size <= 0 or self.intermediate_size % 64 != 0:
            raise ValueError(f"intermediate_size must be a positive multiple of 64, got {self.intermediate_size!r}")
        if type(self.num_experts) is not int or self.num_experts < 2 or self.num_experts % 2 != 0:
            raise ValueError(f"num_experts must be an even integer >= 2, got {self.num_experts!r}")
        max_k = min(self.num_experts, _MAX_TOPK)
        if type(self.top_k) is not int or not 1 <= self.top_k <= max_k:
            raise ValueError(f"top_k must be in [1, {max_k}], got {self.top_k!r}")
        if self.activation not in _SUPPORTED_ACTIVATIONS:
            raise ValueError(
                f"Unsupported activation {self.activation!r}; expected one of {sorted(_SUPPORTED_ACTIVATIONS)}"
            )
        if type(self.norm_topk_prob) is not bool or type(self.expert_scale) is not bool:
            raise TypeError("norm_topk_prob and expert_scale must be bool")
        if type(self.add_residual) is not bool or type(self.gemma4_post_moe) is not bool:
            raise TypeError("add_residual and gemma4_post_moe must be bool")
        if self.add_residual and self.gemma4_post_moe:
            raise ValueError("add_residual and gemma4_post_moe are mutually exclusive")
        if self.rms_norm_eps <= 0:
            raise ValueError("rms_norm_eps must be positive")
        if type(self.weight_bits) is not int or not 4 <= self.weight_bits <= 8:
            raise ValueError(f"weight_bits must be an integer in [4, 8], got {self.weight_bits!r}")
        if self.padded_intermediate % 256 != 0:
            raise ValueError(
                f"Padded intermediate_size ({self.padded_intermediate}) must be a multiple of 256 for 2-macro W4 TE"
            )
        if self.down_k_groups < 10:
            raise ValueError(
                f"intermediate_size={self.intermediate_size} ({self.down_k_groups} K-groups) must be >= 640 "
                "(2-macro TE requires down_k_groups >= 10)"
            )
        validate_w4_projection("intermediate_size", self.intermediate_size)
        if self.num_experts > 448:
            raise ValueError(f"num_experts={self.num_experts} exceeds XH2 VectorTopK limit (448)")

        # Validate weight layouts and DMA alignment for Gate/Up and Down separately.
        gate, _, down = self.weight_layouts
        shards = TILES_PER_CORE * self.num_experts
        for label, layout in (("gate", gate), ("down", down)):
            _, (_, _, exp_total), (_, _, sig_total) = layout.segments
            exp_per_tile = exp_total // shards
            sig_per_tile = sig_total // shards
            if exp_per_tile % 64 != 0 or sig_per_tile % 64 != 0:
                raise ValueError(
                    f"{label} per-tile scale bytes ({exp_per_tile}, {sig_per_tile}) must be multiples of 64"
                )
            if exp_per_tile > (1 << 20) or sig_per_tile > (1 << 20):
                raise ValueError(f"{label} per-tile scale bytes exceed LinearDma limit")

    @property
    def padded_intermediate(self) -> int:
        return (self.intermediate_size + 127) // 128 * 128

    @property
    def gate_k_groups(self) -> int:
        return self.hidden_size // 64

    @property
    def down_k_groups(self) -> int:
        return self.intermediate_size // 64

    @property
    def down_k_pad_groups(self) -> int:
        return self.padded_intermediate // 64

    @property
    def gate_n_blocks(self) -> int:
        return self.padded_intermediate // 256

    @property
    def down_n_blocks(self) -> int:
        return self.hidden_size // 256

    @property
    def input_row_bytes(self) -> int:
        return self.hidden_size // TILES_PER_CORE

    @property
    def output_row_bytes(self) -> int:
        return self.hidden_size * 2 // TILES_PER_CORE

    @property
    def hidden_row_bytes(self) -> int:
        return self.padded_intermediate * 2 // TILES_PER_CORE

    @property
    def product_row_bytes(self) -> int:
        return self.padded_intermediate // TILES_PER_CORE

    @property
    def weight_layouts(self) -> tuple[WeightLayout, WeightLayout, WeightLayout]:
        e, h, i = self.num_experts, self.hidden_size, self.intermediate_size
        quant = SSFP(self.weight_bits)
        return (
            WeightLayout.expert("gate", (e, i, h), quant=quant),
            WeightLayout.expert("up", (e, i, h), quant=quant),
            WeightLayout.expert("down", (e, h, i), quant=quant),
        )

    @property
    def lut(self) -> tuple[bytes, dict]:
        return preset_table(self.activation)


@dataclass(frozen=True)
class MoESchedule:
    """Execution capacity for a single expert invocation within a MoE kernel."""

    capacity: int | None = None

    def resolve_capacity(self, problem: MoEProblem, *, single_expert: bool) -> int:
        cap = problem.rows if self.capacity is None else self.capacity
        if type(cap) is not int or not 1 <= cap <= _MAX_STRIPE:
            raise ValueError(f"capacity must be in [1, {_MAX_STRIPE}], got {cap!r}")
        if single_expert and cap < problem.rows:
            raise ValueError(f"single-expert capacity ({cap}) must be >= rows ({problem.rows})")
        return cap


def _weight_constants(problem: MoEProblem) -> tuple[tuple[str, str, str], ...]:
    gate, _, down = problem.weight_layouts
    e = problem.num_experts
    shards = TILES_PER_CORE * e
    (_, _, gm), (_, g_exp_off, g_exp), (_, g_sig_off, g_sig) = gate.segments
    (_, _, dm), (_, d_exp_off, d_exp), (_, d_sig_off, d_sig) = down.segments
    return (
        ("unsigned", "HiddenSize", f"{problem.hidden_size}u"),
        ("unsigned", "IntermediateSize", f"{problem.intermediate_size}u"),
        ("unsigned", "PaddedIntermediate", f"{problem.padded_intermediate}u"),
        ("unsigned", "NumExperts", f"{e}u"),
        ("unsigned", "TopK", f"{problem.top_k}u"),
        ("unsigned", "WeightBits", f"{problem.weight_bits}u"),
        ("bool", "NormTopkProb", str(problem.norm_topk_prob).lower()),
        ("bool", "HasExpertScale", str(problem.expert_scale).lower()),
        ("unsigned", "GateMantissaStride", f"{gm // e}u"),
        ("unsigned", "GateExponentOffset", f"{g_exp_off}u"),
        ("unsigned", "GateExponentStride", f"{g_exp // shards}u"),
        ("unsigned", "GateSignificandOffset", f"{g_sig_off}u"),
        ("unsigned", "GateSignificandStride", f"{g_sig // shards}u"),
        ("unsigned", "DownMantissaStride", f"{dm // e}u"),
        ("unsigned", "DownExponentOffset", f"{d_exp_off}u"),
        ("unsigned", "DownExponentStride", f"{d_exp // shards}u"),
        ("unsigned", "DownSignificandOffset", f"{d_sig_off}u"),
        ("unsigned", "DownSignificandStride", f"{d_sig // shards}u"),
    )


def _scale_bytes(problem: MoEProblem) -> tuple[int, int]:
    gate, _, down = problem.weight_layouts
    shards = TILES_PER_CORE * problem.num_experts
    g_exp = gate.segments[1][2] // shards
    g_sig = gate.segments[2][2] // shards
    d_exp = down.segments[1][2] // shards
    d_sig = down.segments[2][2] // shards
    return max(g_exp, d_exp), max(g_sig, d_sig)


def expert_sm_layout(problem: MoEProblem, capacity: int) -> SmLayout:
    """Per-tile SM layout for a standalone single-expert W4 kernel."""
    exp_bytes, sig_bytes = _scale_bytes(problem)
    w4_phases = ("project", "pack", "down")
    slots = tuple(SmAllocation(f"slot{i}", i * SLOT_BYTES, SLOT_BYTES, phases=w4_phases) for i in range(RING_SLOTS))
    arena_end = RING_SLOTS * SLOT_BYTES
    exp_buf = exp_bytes + _SCALE_TAIL_BYTES
    sig_buf = sig_bytes + _PARAMS_TAIL_BYTES
    scale_allocs = sm_sequence(
        arena_end,
        w4_phases,
        ("scale0", exp_buf),
        ("params0", sig_buf),
        ("scale1", exp_buf),
        ("params1", sig_buf),
    )
    act_base = _align_up(scale_allocs[-1].end)
    gate_bytes = _align_up(capacity * problem.hidden_row_bytes)
    partial_bytes = _align_up(capacity * _PARTIAL_BYTES_PER_ROW)
    input_bytes = _align_up(capacity * problem.input_row_bytes)
    output_bytes = _align_up(capacity * problem.output_row_bytes)

    gate_off = act_base
    up_off = gate_off + gate_bytes
    partial_off = up_off + gate_bytes
    input_off = partial_off + 2 * partial_bytes
    output_off = input_off + input_bytes

    regions = (
        SmAllocation("raw", 0, _align_up(problem.rows * problem.output_row_bytes), phases=("input",)),
        *slots,
        *scale_allocs,
        SmAllocation("gate", gate_off, gate_bytes, phases=("project", "pack", "down")),
        SmAllocation("up", up_off, gate_bytes, phases=("project", "pack")),
        SmAllocation("partial", partial_off, 2 * partial_bytes, phases=("project", "down")),
        SmAllocation("input", input_off, input_bytes, phases=("input", "project")),
        SmAllocation("output", output_off, output_bytes, phases=("down",)),
    )
    layout = SmLayout(regions, completed_before=(("input", "project"), ("project", "pack"), ("pack", "down")))
    if layout.high_water > SM_LIMIT:
        raise ValueError(f"GenericExpertOp SM peak {layout.high_water} exceeds {SM_LIMIT} bytes")
    return layout


def routed_sm_layout(problem: MoEProblem, capacity: int) -> SmLayout:
    """Per-tile SM layout for a dual-core routed W4 MoE kernel."""
    exp_bytes, sig_bytes = _scale_bytes(problem)
    w4_phases = ("project", "pack", "down")
    all_expert = ("gather", *w4_phases, "mac")
    slots = tuple(SmAllocation(f"slot{i}", i * SLOT_BYTES, SLOT_BYTES, phases=w4_phases) for i in range(RING_SLOTS))
    arena_end = RING_SLOTS * SLOT_BYTES
    exp_buf = exp_bytes + _SCALE_TAIL_BYTES
    sig_buf = sig_bytes + _PARAMS_TAIL_BYTES
    scale_allocs = sm_sequence(
        arena_end,
        w4_phases,
        ("scale0", exp_buf),
        ("params0", sig_buf),
        ("scale1", exp_buf),
        ("params1", sig_buf),
    )
    act_base = _align_up(scale_allocs[-1].end)
    gate_bytes = _align_up(capacity * problem.hidden_row_bytes)
    partial_bytes = _align_up(capacity * _PARTIAL_BYTES_PER_ROW)
    input_bytes = _align_up(capacity * problem.input_row_bytes)
    output_bytes = _align_up(capacity * problem.output_row_bytes)

    gate_off = act_base
    up_off = gate_off + gate_bytes
    partial_off = up_off + gate_bytes
    input_off = partial_off + 2 * partial_bytes
    output_off = input_off + input_bytes

    # Persistent window buffers survive the entire expert loop.
    win_base = output_off + output_bytes
    win_input_bytes = _align_up(problem.rows * problem.input_row_bytes)
    win_accum_bytes = _align_up(problem.rows * problem.output_row_bytes)
    probs_bytes = _align_up(problem.rows * problem.num_experts * 2)
    expert_scale_bytes = _align_up(problem.num_experts * 2) if problem.expert_scale else 64
    topk_table_bytes = _align_up(problem.rows * _TOPK_SCRATCH_BYTES)

    win_input_off = win_base
    win_accum_off = win_input_off + win_input_bytes
    routing_off = win_accum_off + win_accum_bytes
    probs_off = routing_off + topk_table_bytes
    expert_scale_off = probs_off + probs_bytes
    post_end = expert_scale_off + expert_scale_bytes

    regions: list[SmAllocation] = [
        SmAllocation("raw", 0, _align_up(problem.rows * problem.output_row_bytes), phases=("startup",)),
        *slots,
        *scale_allocs,
        SmAllocation("gate", gate_off, gate_bytes, phases=("project", "pack", "down")),
        SmAllocation("up", up_off, gate_bytes, phases=("project", "pack")),
        SmAllocation("partial", partial_off, 2 * partial_bytes, phases=("project", "down")),
        SmAllocation("input", input_off, input_bytes, phases=("gather", "project")),
        SmAllocation("output", output_off, output_bytes, phases=("down", "mac")),
        SmAllocation("win_input", win_input_off, win_input_bytes, phases=("startup", *all_expert)),
        SmAllocation("win_accum", win_accum_off, win_accum_bytes, phases=("startup", *all_expert, "reduce")),
        SmAllocation("routing", routing_off, topk_table_bytes, phases=("startup",)),
        SmAllocation("probs", probs_off, probs_bytes, phases=("startup",)),
        SmAllocation("expert_scale", expert_scale_off, expert_scale_bytes, phases=("startup",)),
        SmAllocation("peer", 0, _align_up(problem.rows * problem.output_row_bytes), phases=("reduce",)),
    ]
    if problem.gemma4_post_moe:
        norm_w_bytes = _align_up(problem.hidden_size * 2 // TILES_PER_CORE)
        scalar_bytes = 128
        norm_scratch_bytes = 4 * problem.rows * 64
        post_norm2_off = max(_align_up(post_end), _align_up(problem.rows * problem.output_row_bytes))
        post_norm_off = post_norm2_off + norm_w_bytes
        scalar_off = post_norm_off + norm_w_bytes
        norm_scratch_off = scalar_off + scalar_bytes
        regions.extend(
            (
                SmAllocation("post_norm2_w", post_norm2_off, norm_w_bytes, phases=("reduce",)),
                SmAllocation("post_norm_w", post_norm_off, norm_w_bytes, phases=("reduce",)),
                SmAllocation("layer_scalar_buf", scalar_off, scalar_bytes, phases=("reduce",)),
                SmAllocation("norm_scratch", norm_scratch_off, norm_scratch_bytes, phases=("reduce",)),
            )
        )
    layout = SmLayout(
        tuple(regions),
        completed_before=(
            ("startup", "gather"),
            ("gather", "project"),
            ("project", "pack"),
            ("pack", "down"),
            ("down", "mac"),
            ("mac", "reduce"),
        ),
    )
    if layout.high_water > SM_LIMIT:
        raise ValueError(f"GenericMoEOp SM peak {layout.high_water} exceeds {SM_LIMIT} bytes")
    return layout


def build_expert_plan(problem: MoEProblem, expert_id: int, schedule: MoESchedule) -> KernelPlan:
    if type(expert_id) is not int or not 0 <= expert_id < problem.num_experts:
        raise ValueError(f"expert_id must be in [0, {problem.num_experts}), got {expert_id!r}")
    capacity = schedule.resolve_capacity(problem, single_expert=True)
    layouts = problem.weight_layouts
    _, descriptor = problem.lut
    data = Port((1, problem.rows, problem.hidden_size), "128C", (1, 1, 128))
    spec = KernelSpecV2(
        name="generic_expert",
        ncore=1,
        inputs=(data,),
        outputs=(data,),
        weights=tuple((w.role, w.port) for w in layouts),
        weight_layouts=tuple((w.role, w.fingerprint) for w in layouts),
        lut_header=descriptor,
    )
    sm = expert_sm_layout(problem, capacity)
    exp_bytes, sig_bytes = _scale_bytes(problem)
    config = ConfigHeader.from_spec(
        spec,
        filename="generic_expert_config_gen.h",
        namespace="tiiny::moe::generic::gen",
        input_names=("Hidden",),
        constants=(
            *_weight_constants(problem),
            ("unsigned", "Rows", f"{problem.rows}u"),
            ("unsigned", "Capacity", f"{capacity}u"),
            ("unsigned", "ExpertId", f"{expert_id}u"),
            ("unsigned", "ScaleBufBytes", f"{exp_bytes + _SCALE_TAIL_BYTES}u"),
            ("unsigned", "ParamsBufBytes", f"{sig_bytes + _PARAMS_TAIL_BYTES}u"),
            ("unsigned", "ScaleTailBytes", f"{_SCALE_TAIL_BYTES}u"),
            ("unsigned", "ParamsTailBytes", f"{_PARAMS_TAIL_BYTES}u"),
            ("bool", "DoublePartial", "true"),
        ),
        sm=sm,
    )
    wtag = f"_w{problem.weight_bits}" if problem.weight_bits != 4 else ""
    return KernelPlan(
        spec,
        config=config,
        weight_layouts=tuple((w.role, w) for w in layouts),
        variant=f"h{problem.hidden_size}_i{problem.intermediate_size}_e{problem.num_experts}_{problem.activation}{wtag}",
    )


def build_routed_plan(problem: MoEProblem, schedule: MoESchedule) -> KernelPlan:
    if problem.top_k > _ROUTED_TOPK_LANES:
        raise ValueError(f"GenericMoEOp requires top_k <= {_ROUTED_TOPK_LANES} per routing line, got {problem.top_k}")
    if problem.num_experts < 32 or problem.num_experts % 32 != 0:
        raise ValueError(
            f"GenericMoEOp requires num_experts >= 32 and a multiple of 32 for 64B-aligned Probs DMA, "
            f"got {problem.num_experts}"
        )
    capacity = schedule.resolve_capacity(problem, single_expert=False)
    gate, up, down = problem.weight_layouts
    weights = [(w.role, w.port) for w in (gate, up, down)]
    weight_fps = [(w.role, w.fingerprint) for w in (gate, up, down)]
    weight_entries: list[tuple[str, WeightLayout]] = [(w.role, w) for w in (gate, up, down)]
    if problem.expert_scale:
        scale_port = Port((problem.num_experts,), "128C", (128,), "float16")
        weights.append(("expert_scale", scale_port))
    _, descriptor = problem.lut
    hidden_port = Port((1, problem.rows, problem.hidden_size), "128C", (1, 1, 128))
    probs_port = Port((1, problem.rows, problem.num_experts), "128C", (1, 1, 128))
    ws_port = Port((1, problem.rows, problem.hidden_size), "NativeLayout", (1, 1, 1))
    inputs: list[Port] = [hidden_port, probs_port]
    input_names: list[str] = ["Hidden", "Probs"]
    if problem.add_residual:
        inputs.append(hidden_port)
        input_names.append("Residual")
    elif problem.gemma4_post_moe:
        inputs.extend((hidden_port, hidden_port))
        input_names.extend(("Attended", "Dense"))
        norm_port = Port((problem.hidden_size,), "128C", (128,), "float16")
        weights.extend(
            (
                ("post_norm2_weight", norm_port),
                ("post_norm_weight", norm_port),
                ("layer_scalar", Port((128,), "128C", (128,), "float16")),
            )
        )
    spec = KernelSpecV2(
        name="generic_moe",
        ncore=2,
        inputs=tuple(inputs),
        outputs=(hidden_port,),
        weights=tuple(weights),
        weight_layouts=tuple(weight_fps),
        workspaces=(ws_port,),
        lut_header=descriptor,
    )
    sm = routed_sm_layout(problem, capacity)
    exp_bytes, sig_bytes = _scale_bytes(problem)
    config = ConfigHeader.from_spec(
        spec,
        filename="generic_moe_config_gen.h",
        namespace="tiiny::moe::generic::gen",
        input_names=tuple(input_names),
        workspace_names=("Workspace",),
        constants=(
            *_weight_constants(problem),
            ("unsigned", "Rows", f"{problem.rows}u"),
            ("unsigned", "Capacity", f"{capacity}u"),
            ("unsigned", "ScaleBufBytes", f"{exp_bytes + _SCALE_TAIL_BYTES}u"),
            ("unsigned", "ParamsBufBytes", f"{sig_bytes + _PARAMS_TAIL_BYTES}u"),
            ("unsigned", "ScaleTailBytes", f"{_SCALE_TAIL_BYTES}u"),
            ("unsigned", "ParamsTailBytes", f"{_PARAMS_TAIL_BYTES}u"),
            ("bool", "DoublePartial", "true"),
            ("bool", "AddResidual", str(problem.add_residual).lower()),
            ("bool", "Gemma4PostMoe", str(problem.gemma4_post_moe).lower()),
            ("float", "RmsNormEps", f"{problem.rms_norm_eps:.8e}f"),
        ),
        sm=sm,
    )
    wtag = f"_w{problem.weight_bits}" if problem.weight_bits != 4 else ""
    scale_tag = "_es" if problem.expert_scale else ""
    norm_tag = "_norm" if problem.norm_topk_prob else ""
    epi_tag = "_res" if problem.add_residual else ("_g4post" if problem.gemma4_post_moe else "")
    return KernelPlan(
        spec,
        config=config,
        weight_layouts=tuple(weight_entries),
        variant=(
            f"h{problem.hidden_size}_i{problem.intermediate_size}_e{problem.num_experts}"
            f"_r{problem.rows}_{problem.activation}{norm_tag}{scale_tag}{epi_tag}{wtag}"
        ),
    )
