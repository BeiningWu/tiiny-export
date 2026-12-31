"""Problem, schedule, SM layout and config header planning for parameterized W4 dense MLP."""

from __future__ import annotations

from dataclasses import dataclass

from ....kernel_op import KernelPlan
from ....spec import KernelSpecV2, Port
from ....weights import SSFP
from ....xh2.config_gen import ConfigHeader
from ....xh2.linear import RING_SLOTS, SLOT_BYTES, TILES_PER_CORE, validate_w4_hidden_size
from ....xh2.lut import preset_table
from ....xh2.resources import SM_LIMIT, SmAllocation, SmLayout, sm_sequence
from ....xh2.weights import WeightLayout


_MAX_ROWS = 256
_DEFAULT_STRIPE_BLOCKS = 4  # 4 * 256 = 1024 intermediate channels (16 Down K-groups = 1 TE step).
_SUPPORTED_ACTIVATIONS = frozenset(("silu", "gelu_tanh", "gelu", "gelu_exact", "relu", "sigmoid", "tanh"))
_PARAMS_TAIL_BYTES = 256
_SCALE_TAIL_BYTES = 128
_PARTIAL_BYTES_PER_ROW = 256
_ALIGN = 64


def _align_up(value: int, align: int = _ALIGN) -> int:
    return (value + align - 1) // align * align


@dataclass(frozen=True)
class W4MlpProblem:
    """Logical geometry for a dual-core bias-free W4 dense gated MLP."""

    rows: int
    hidden_size: int
    intermediate_size: int
    activation: str = "silu"
    fuse_norm: bool = False
    rms_norm_eps: float = 1e-6
    add_residual: bool = False
    post_norm: bool = False
    weight_bits: int = 4

    def __post_init__(self) -> None:
        if type(self.rows) is not int or not 1 <= self.rows <= _MAX_ROWS:
            raise ValueError(f"rows must be an integer in [1, {_MAX_ROWS}], got {self.rows!r}")
        validate_w4_hidden_size(self.hidden_size)
        if type(self.intermediate_size) is not int or self.intermediate_size < 512 or self.intermediate_size % 64 != 0:
            raise ValueError(f"intermediate_size must be a multiple of 64 >= 512, got {self.intermediate_size!r}")
        if self.intermediate_size % 256 not in (0, 64):
            raise ValueError(
                f"intermediate_size % 256 must be 0 or 64 (tail 64C supported), got {self.intermediate_size!r}"
            )
        if self.intermediate_size % 256 == 64 and self.full_i_blocks < 4:
            raise ValueError("tail 64C requires at least 4 full 256-channel intermediate blocks")
        if self.activation not in _SUPPORTED_ACTIVATIONS:
            raise ValueError(f"Unsupported activation {self.activation!r}")
        if type(self.fuse_norm) is not bool or type(self.add_residual) is not bool or type(self.post_norm) is not bool:
            raise TypeError("fuse_norm, add_residual and post_norm must be bool")
        if self.post_norm and self.add_residual:
            raise ValueError("post_norm and add_residual cannot both be enabled")
        if self.rms_norm_eps <= 0:
            raise ValueError("rms_norm_eps must be positive")
        if type(self.weight_bits) is not int or not 4 <= self.weight_bits <= 8:
            raise ValueError(f"weight_bits must be an integer in [4, 8], got {self.weight_bits!r}")
        # Validate WeightLayout.linear_w4 constraints.
        _ = self.weight_layouts

    @property
    def gate_k_groups(self) -> int:
        return self.hidden_size // 64

    @property
    def down_k_groups(self) -> int:
        return self.intermediate_size // 64

    @property
    def down_n_blocks(self) -> int:
        return self.hidden_size // 256

    @property
    def full_i_blocks(self) -> int:
        return self.intermediate_size // 256

    @property
    def tail_channels(self) -> int:
        return self.intermediate_size % 256

    @property
    def core0_blocks(self) -> int:
        rem = self.full_i_blocks - (2 if self.tail_channels == 64 else 0)
        return (rem + 1) // 2

    @property
    def core1_blocks(self) -> int:
        rem = self.full_i_blocks - (2 if self.tail_channels == 64 else 0)
        return rem - self.core0_blocks

    @property
    def gate_padded_width(self) -> int:
        return self.weight_layouts[0].padded_width

    @property
    def weight_layouts(self) -> tuple[WeightLayout, WeightLayout, WeightLayout]:
        quant = SSFP(self.weight_bits)
        return (
            WeightLayout.linear_w4(self.hidden_size, self.intermediate_size, quant=quant),
            WeightLayout.linear_w4(self.hidden_size, self.intermediate_size, quant=quant),
            WeightLayout.linear_w4(self.intermediate_size, self.hidden_size, quant=quant),
        )

    @property
    def lut(self) -> tuple[bytes, dict]:
        return preset_table(self.activation)


@dataclass(frozen=True)
class W4MlpSchedule:
    """Stripe width (in 256-channel blocks) for intermediate tiling."""

    stripe_blocks: int = _DEFAULT_STRIPE_BLOCKS

    def resolve_stripe_blocks(self, problem: W4MlpProblem) -> int:
        sb = self.stripe_blocks
        if type(sb) is not int or not 1 <= sb <= 4:
            raise ValueError(f"stripe_blocks must be in [1, 4], got {sb!r}")
        max_core = max(problem.core0_blocks, problem.core1_blocks, 3 if problem.tail_channels == 64 else 1)
        return min(sb, max_core) if problem.tail_channels == 0 else max(min(sb, max_core), 3)


def _scale_buf_sizes(problem: W4MlpProblem, stripe_blocks: int) -> tuple[int, int]:
    # Per-tile scale bytes for one stripe: Gate/Up (stripe_blocks * 2 b128 * gate_k_groups)
    # vs Down (down_n_blocks * 2 b128 * stripe_k_groups). Odd down_k_groups keeps full table
    # in persistent down_exp_full/down_sig_full loaded once before the stripe loop.
    gate_exp = stripe_blocks * 2 * problem.gate_k_groups * 32
    stripe_down_kg = min(problem.down_k_groups, 12 if problem.tail_channels == 64 else stripe_blocks * 4)
    down_exp = problem.down_n_blocks * 2 * stripe_down_kg * 32
    exp_bytes = max(gate_exp, down_exp)
    # Round up to 64B so LinearDma/tail zeroing stay 64B-aligned.
    return _align_up(exp_bytes, 64), _align_up(exp_bytes * 2, 64)


def mlp_sm_layout(problem: W4MlpProblem, stripe_blocks: int) -> SmLayout:
    exp_bytes, sig_bytes = _scale_buf_sizes(problem, stripe_blocks)
    exp_buf = exp_bytes + _SCALE_TAIL_BYTES
    sig_buf = sig_bytes + _PARAMS_TAIL_BYTES
    # Keep Sm::gate/up sized for at least 3 blocks (12 K-groups) so 2-macro TE can zero-pad Blocks<3.
    stripe_inter = max(stripe_blocks, 3) * 256
    input_row_bytes = problem.hidden_size // TILES_PER_CORE
    output_row_bytes = problem.hidden_size * 2 // TILES_PER_CORE
    hidden_row_bytes = stripe_inter * 2 // TILES_PER_CORE

    phases = ("project", "pack", "down")
    slots = tuple(SmAllocation(f"slot{i}", i * SLOT_BYTES, SLOT_BYTES, phases=phases) for i in range(RING_SLOTS))
    scales = sm_sequence(
        RING_SLOTS * SLOT_BYTES,
        phases,
        ("scale0", exp_buf),
        ("params0", sig_buf),
        ("scale1", exp_buf),
        ("params1", sig_buf),
    )
    act_base = _align_up(scales[-1].end)
    gate_bytes = _align_up(problem.rows * hidden_row_bytes)
    partial_bytes = _align_up(problem.rows * _PARTIAL_BYTES_PER_ROW)
    input_bytes = _align_up(problem.rows * input_row_bytes)
    output_bytes = _align_up(problem.rows * output_row_bytes)
    raw_bytes = _align_up(problem.rows * output_row_bytes)
    norm_w_bytes = _align_up(problem.hidden_size * 2 // TILES_PER_CORE)

    gate_off = act_base
    up_off = gate_off + gate_bytes
    partial_off = up_off + gate_bytes
    # Persistent buffers survive the entire stripe loop.
    input_off = partial_off + 2 * partial_bytes
    accum_off = input_off + input_bytes
    res_bytes = output_bytes if problem.add_residual else 64
    res_off = accum_off + output_bytes
    norm_w_off = res_off + res_bytes
    norm_scratch_bytes = 4 * problem.rows * 64 if (problem.fuse_norm or problem.post_norm) else 0
    in_norm_w_bytes = norm_w_bytes if problem.fuse_norm else 0
    post_norm_w_off = norm_w_off + in_norm_w_bytes
    post_norm_w_bytes = norm_w_bytes if problem.post_norm else 0
    norm_scratch_off = post_norm_w_off + post_norm_w_bytes
    odd_down = problem.down_k_groups % 2 != 0
    down_full_exp_bytes = _align_up(problem.down_n_blocks * 2 * problem.down_k_groups * 32, 64) if odd_down else 0
    down_full_sig_bytes = down_full_exp_bytes * 2
    down_full_exp_off = norm_scratch_off + norm_scratch_bytes
    down_full_sig_off = down_full_exp_off + down_full_exp_bytes
    tail_exp_off = down_full_sig_off + down_full_sig_bytes
    tail_sig_off = tail_exp_off + _align_up(problem.gate_k_groups * 32 * 2)

    all_p = ("startup", *phases, "reduce")
    regions = [
        SmAllocation("raw", 0, raw_bytes, phases=("startup",)),
        *slots,
        *scales,
        SmAllocation("gate", gate_off, gate_bytes, phases=phases),
        SmAllocation("up", up_off, gate_bytes, phases=("project", "pack")),
        SmAllocation("partial", partial_off, 2 * partial_bytes, phases=("project", "down")),
        SmAllocation("input", input_off, input_bytes, phases=all_p),
        SmAllocation("accum", accum_off, output_bytes, phases=("startup", *phases, "reduce")),
        SmAllocation("peer", 0, output_bytes, phases=("reduce",)),
        SmAllocation("residual", res_off, res_bytes, phases=all_p),
        SmAllocation("tail_exp", tail_exp_off, _align_up(problem.gate_k_groups * 32 * 2), phases=("project", "down")),
        SmAllocation("tail_sig", tail_sig_off, _align_up(problem.gate_k_groups * 64 * 2), phases=("project", "down")),
    ]
    if odd_down:
        regions.append(SmAllocation("down_exp_full", down_full_exp_off, down_full_exp_bytes, phases=all_p))
        regions.append(SmAllocation("down_sig_full", down_full_sig_off, down_full_sig_bytes, phases=all_p))
    if problem.fuse_norm:
        regions.append(SmAllocation("norm_w", norm_w_off, norm_w_bytes, phases=("startup",)))
    if problem.post_norm:
        regions.append(SmAllocation("post_norm_w", post_norm_w_off, post_norm_w_bytes, phases=all_p))
    if problem.fuse_norm or problem.post_norm:
        scratch_phases = (
            ("startup", "reduce")
            if (problem.fuse_norm and problem.post_norm)
            else (("startup",) if problem.fuse_norm else ("reduce",))
        )
        regions.append(SmAllocation("norm_scratch", norm_scratch_off, norm_scratch_bytes, phases=scratch_phases))
    layout = SmLayout(
        tuple(regions),
        completed_before=(
            ("startup", "project"),
            ("project", "pack"),
            ("pack", "down"),
            ("down", "reduce"),
        ),
    )
    if layout.high_water > SM_LIMIT:
        raise ValueError(f"GenericW4MlpOp SM peak {layout.high_water} exceeds {SM_LIMIT} bytes")
    return layout


def build_w4_mlp_plan(problem: W4MlpProblem, schedule: W4MlpSchedule) -> KernelPlan:
    stripe_blocks = schedule.resolve_stripe_blocks(problem)
    gate, up, down = problem.weight_layouts
    _, (_, g_exp_off, _), (_, g_sig_off, _) = gate.segments
    _, (_, d_exp_off, _), (_, d_sig_off, _) = down.segments

    weights: list[tuple[str, Port]] = []
    weight_fps: list[tuple[str, str]] = []
    weight_entries: list[tuple[str, WeightLayout]] = []
    if problem.fuse_norm:
        weights.append(("norm_weight", Port((problem.hidden_size,), "128C", (128,), "float16")))
    if problem.post_norm:
        weights.append(("post_norm_weight", Port((problem.hidden_size,), "128C", (128,), "float16")))
    for name, layout in (("gate", gate), ("up", up), ("down", down)):
        weights.append((name, layout.port))
        weight_fps.append((name, layout.fingerprint))
        weight_entries.append((name, layout))

    _, descriptor = problem.lut
    data = Port((1, problem.rows, problem.hidden_size), "128C", (1, 1, 128))
    ws = Port((1, problem.rows, problem.hidden_size), "NativeLayout", (1, 1, 1))
    spec = KernelSpecV2(
        name="generic_w4_mlp",
        ncore=2,
        inputs=(data,),
        outputs=(data,),
        weights=tuple(weights),
        weight_layouts=tuple(weight_fps),
        workspaces=(ws,),
        lut_header=descriptor,
    )
    sm = mlp_sm_layout(problem, stripe_blocks)
    exp_bytes, sig_bytes = _scale_buf_sizes(problem, stripe_blocks)
    config = ConfigHeader.from_spec(
        spec,
        filename="generic_w4_mlp_config_gen.h",
        namespace="tiiny::ffn::w4::gen",
        input_names=("Hidden",),
        workspace_names=("Workspace",),
        constants=(
            ("unsigned", "Rows", f"{problem.rows}u"),
            ("unsigned", "HiddenSize", f"{problem.hidden_size}u"),
            ("unsigned", "IntermediateSize", f"{problem.intermediate_size}u"),
            ("unsigned", "GatePaddedWidth", f"{problem.gate_padded_width}u"),
            ("unsigned", "StripeBlocks", f"{stripe_blocks}u"),
            ("unsigned", "Core0Blocks", f"{problem.core0_blocks}u"),
            ("unsigned", "Core1Blocks", f"{problem.core1_blocks}u"),
            ("unsigned", "TailChannels", f"{problem.tail_channels}u"),
            ("unsigned", "WeightBits", f"{problem.weight_bits}u"),
            ("bool", "FuseNorm", str(problem.fuse_norm).lower()),
            ("bool", "PostNorm", str(problem.post_norm).lower()),
            ("bool", "AddResidual", str(problem.add_residual).lower()),
            ("float", "RmsNormEps", f"{problem.rms_norm_eps:.8e}f"),
            ("unsigned", "GateExpOffset", f"{g_exp_off}u"),
            ("unsigned", "GateSigOffset", f"{g_sig_off}u"),
            ("unsigned", "DownExpOffset", f"{d_exp_off}u"),
            ("unsigned", "DownSigOffset", f"{d_sig_off}u"),
            ("unsigned", "ScaleBufBytes", f"{exp_bytes + _SCALE_TAIL_BYTES}u"),
            ("unsigned", "ParamsBufBytes", f"{sig_bytes + _PARAMS_TAIL_BYTES}u"),
            ("unsigned", "ScaleTailBytes", f"{_SCALE_TAIL_BYTES}u"),
            ("unsigned", "ParamsTailBytes", f"{_PARAMS_TAIL_BYTES}u"),
            ("bool", "DoublePartial", "true"),
        ),
        sm=sm,
    )
    wtag = f"_w{problem.weight_bits}" if problem.weight_bits != 4 else ""
    flags = (
        f"{'_norm' if problem.fuse_norm else ''}"
        f"{'_pnorm' if problem.post_norm else ''}"
        f"{'_res' if problem.add_residual else ''}"
    )
    return KernelPlan(
        spec,
        config=config,
        weight_layouts=tuple(weight_entries),
        variant=f"h{problem.hidden_size}_i{problem.intermediate_size}_r{problem.rows}_s{stripe_blocks}_{problem.activation}{flags}{wtag}",
    )
