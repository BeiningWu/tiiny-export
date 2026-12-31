"""Problem, schedule, SM layout and config header planning for fused W4 QKV+Norm+RoPE."""

from __future__ import annotations

from dataclasses import dataclass

from ....kernel_op import KernelPlan
from ....spec import KernelSpecV2, Port
from ....weights import SSFP
from ....xh2.config_gen import ConfigHeader
from ....xh2.linear import RING_SLOTS, SLOT_BYTES, TILES_PER_CORE, validate_w4_hidden_size
from ....xh2.resources import SM_LIMIT, SmAllocation, SmLayout, sm_sequence
from ....xh2.weights import WeightLayout


_MAX_ROWS = 256
_DEFAULT_TILE_ROWS = 256
_NORM_BATCH_HEADS = 4
_PARAMS_TAIL_BYTES = 256
_SCALE_TAIL_BYTES = 128
_PARTIAL_BYTES_PER_ROW = 256
_ALIGN = 64


def _align_up(value: int, align: int = _ALIGN) -> int:
    return (value + align - 1) // align * align


@dataclass(frozen=True)
class W4QkvRopeProblem:
    """Logical geometry for dual-core head-sharded fused W4 QKV + Norm + RoPE."""

    rows: int
    context_length: int
    hidden_size: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rms_norm_eps: float = 1e-6
    q_scale: float | None = None
    v_norm: bool = False
    weight_bits: int = 4

    def __post_init__(self) -> None:
        if type(self.rows) is not int or not 1 <= self.rows <= _MAX_ROWS:
            raise ValueError(f"rows must be in [1, {_MAX_ROWS}], got {self.rows!r}")
        if type(self.context_length) is not int or self.context_length < self.rows:
            raise ValueError("context_length must be >= rows")
        validate_w4_hidden_size(self.hidden_size)
        if self.head_dim not in (128, 256):
            raise ValueError(f"head_dim must be 128 or 256, got {self.head_dim!r}")
        if self.num_heads < 2 or self.num_heads % 2 != 0:
            raise ValueError("num_heads must be an even integer >= 2")
        if self.num_kv_heads < 2 or self.num_kv_heads % 2 != 0:
            raise ValueError("num_kv_heads must be an even integer >= 2")
        if self.core_q_width % 256 != 0 or self.core_kv_width % 256 != 0:
            raise ValueError("per-core Q and KV projection widths must be multiples of 256")
        if type(self.v_norm) is not bool:
            raise TypeError("v_norm must be bool")
        if self.rms_norm_eps <= 0:
            raise ValueError("rms_norm_eps must be positive")
        if type(self.weight_bits) is not int or not 4 <= self.weight_bits <= 8:
            raise ValueError(f"weight_bits must be an integer in [4, 8], got {self.weight_bits!r}")
        _ = self.weight_layouts

    @property
    def resolved_q_scale(self) -> float:
        return (self.head_dim**-0.5) if self.q_scale is None else float(self.q_scale)

    @property
    def q_width(self) -> int:
        return self.num_heads * self.head_dim

    @property
    def kv_width(self) -> int:
        return self.num_kv_heads * self.head_dim

    @property
    def core_q_heads(self) -> int:
        return self.num_heads // 2

    @property
    def core_kv_heads(self) -> int:
        return self.num_kv_heads // 2

    @property
    def core_q_width(self) -> int:
        return self.core_q_heads * self.head_dim

    @property
    def core_kv_width(self) -> int:
        return self.core_kv_heads * self.head_dim

    @property
    def k_groups(self) -> int:
        return self.hidden_size // 64

    @property
    def weight_layouts(self) -> tuple[WeightLayout, WeightLayout, WeightLayout]:
        quant = SSFP(self.weight_bits)
        return (
            WeightLayout.linear_w4(self.hidden_size, self.q_width, quant=quant),
            WeightLayout.linear_w4(self.hidden_size, self.kv_width, quant=quant),
            WeightLayout.linear_w4(self.hidden_size, self.kv_width, quant=quant),
        )


@dataclass(frozen=True)
class W4QkvRopeSchedule:
    """Row tile size for processing long sequences within 4 MiB SM."""

    tile_rows: int = _DEFAULT_TILE_ROWS

    def resolve_tile_rows(self, problem: W4QkvRopeProblem) -> int:
        tr = min(self.tile_rows, problem.rows)
        if type(tr) is not int or not 1 <= tr <= 256:
            raise ValueError(f"tile_rows must be in [1, 256], got {tr!r}")
        if problem.rows > tr and problem.rows % tr != 0:
            raise ValueError(f"rows ({problem.rows}) must be divisible by tile_rows ({tr})")
        return tr


def _scale_buf_sizes(problem: W4QkvRopeProblem) -> tuple[int, int]:
    max_blocks = max(problem.core_q_width, problem.core_kv_width) // 256
    exp_bytes = _align_up(max_blocks * 2 * problem.k_groups * 32, 64)
    return exp_bytes, exp_bytes * 2


def qkv_rope_sm_layout(problem: W4QkvRopeProblem, tile_rows: int) -> SmLayout:
    exp_bytes, sig_bytes = _scale_buf_sizes(problem)
    exp_buf = exp_bytes + _SCALE_TAIL_BYTES
    sig_buf = sig_bytes + _PARAMS_TAIL_BYTES
    h_row_bytes = problem.hidden_size * 2 // TILES_PER_CORE
    in_pack_bytes = problem.hidden_size // TILES_PER_CORE
    q_row_bytes = problem.core_q_width * 2 // TILES_PER_CORE
    kv_row_bytes = problem.core_kv_width * 2 // TILES_PER_CORE
    d_tile_bytes = problem.head_dim * 2 // TILES_PER_CORE
    batch_heads = min(max(problem.core_q_heads, problem.core_kv_heads), _NORM_BATCH_HEADS)
    norm_scratch_bytes = 4 * (batch_heads * tile_rows) * 64
    rope_tmp_bytes = batch_heads * tile_rows * d_tile_bytes if problem.head_dim == 128 else 64

    phases = ("norm", "project", "epilogue")
    slots = tuple(SmAllocation(f"slot{i}", i * SLOT_BYTES, SLOT_BYTES, phases=phases) for i in range(RING_SLOTS))
    scales = sm_sequence(
        RING_SLOTS * SLOT_BYTES,
        ("project",),
        ("scale0", exp_buf),
        ("params0", sig_buf),
        ("scale1", exp_buf),
        ("params1", sig_buf),
    )
    act_base = _align_up(scales[-1].end)
    raw_bytes = _align_up(tile_rows * h_row_bytes)
    in_bytes = _align_up(tile_rows * in_pack_bytes)
    out_bytes = _align_up(tile_rows * max(q_row_bytes, kv_row_bytes))
    partial_bytes = _align_up(tile_rows * _PARTIAL_BYTES_PER_ROW)
    rope_bytes = _align_up(tile_rows * d_tile_bytes)
    in_w_bytes = _align_up(h_row_bytes)
    qk_w_bytes = _align_up(d_tile_bytes)

    raw_off = act_base
    in_off = raw_off + raw_bytes
    out_off = in_off + in_bytes
    partial_off = out_off + out_bytes
    rope_tmp_off = partial_off + 2 * partial_bytes
    cos_off = rope_tmp_off + _align_up(rope_tmp_bytes)
    sin_off = cos_off + rope_bytes
    in_w_off = sin_off + rope_bytes
    q_w_off = in_w_off + in_w_bytes
    k_w_off = q_w_off + qk_w_bytes
    norm_scr_off = k_w_off + qk_w_bytes

    regions = (
        *slots,
        *scales,
        SmAllocation("raw", raw_off, raw_bytes, phases=("norm",)),
        SmAllocation("input", in_off, in_bytes, phases=("norm", "project")),
        SmAllocation("proj_out", out_off, out_bytes, phases=("project", "epilogue")),
        SmAllocation("partial", partial_off, 2 * partial_bytes, phases=("project",)),
        SmAllocation("rope_tmp", rope_tmp_off, _align_up(rope_tmp_bytes), phases=("epilogue",)),
        SmAllocation("cos_buf", cos_off, rope_bytes, phases=("norm", "project", "epilogue")),
        SmAllocation("sin_buf", sin_off, rope_bytes, phases=("norm", "project", "epilogue")),
        SmAllocation("input_norm_w", in_w_off, in_w_bytes, phases=("norm",)),
        SmAllocation("q_norm_w", q_w_off, qk_w_bytes, phases=("norm", "project", "epilogue")),
        SmAllocation("k_norm_w", k_w_off, qk_w_bytes, phases=("norm", "project", "epilogue")),
        SmAllocation("norm_scratch", norm_scr_off, norm_scratch_bytes, phases=("norm", "epilogue")),
    )
    layout = SmLayout(
        regions,
        completed_before=(("norm", "project"), ("project", "epilogue")),
    )
    if layout.high_water > SM_LIMIT:
        raise ValueError(f"GenericW4QkvRopeOp SM peak {layout.high_water} exceeds {SM_LIMIT} bytes")
    return layout


def build_w4_qkv_rope_plan(problem: W4QkvRopeProblem, schedule: W4QkvRopeSchedule) -> KernelPlan:
    tile_rows = schedule.resolve_tile_rows(problem)
    ql, kl, vl = problem.weight_layouts
    (_, (_, q_exp_off, _), (_, q_sig_off, _)) = ql.segments
    (_, (_, k_exp_off, _), (_, k_sig_off, _)) = kl.segments

    weights = (
        ("input_norm", Port((1, 1, problem.hidden_size), "128C", (1, 1, 128), "float16")),
        ("q_proj", ql.port),
        ("k_proj", kl.port),
        ("v_proj", vl.port),
        ("q_norm", Port((1, 1, problem.head_dim), "128C", (1, 1, 128), "float16")),
        ("k_norm", Port((1, 1, problem.head_dim), "128C", (1, 1, 128), "float16")),
        ("cos_table", Port((1, problem.context_length, problem.head_dim), "128C", (1, 1, 128), "float16")),
        ("sin_table", Port((1, problem.context_length, problem.head_dim), "128C", (1, 1, 128), "float16")),
    )
    weight_fps = (
        ("q_proj", ql.fingerprint),
        ("k_proj", kl.fingerprint),
        ("v_proj", vl.fingerprint),
    )
    weight_entries = (("q_proj", ql), ("k_proj", kl), ("v_proj", vl))

    spec = KernelSpecV2(
        name="generic_w4_qkv_rope",
        ncore=2,
        inputs=(
            Port((1, problem.rows, problem.hidden_size), "128C", (1, 1, 128)),
            Port((1,), "64C", (64,), dtype="int32"),
        ),
        outputs=(
            Port((1, problem.num_heads, problem.rows, problem.head_dim), "128C", (1, 1, 1, 128)),
            Port((1, problem.num_kv_heads, problem.rows, problem.head_dim), "128C", (1, 1, 1, 128)),
            Port((1, problem.num_kv_heads, problem.rows, problem.head_dim), "128C", (1, 1, 1, 128)),
        ),
        weights=weights,
        weight_layouts=weight_fps,
    )
    sm = qkv_rope_sm_layout(problem, tile_rows)
    exp_bytes, sig_bytes = _scale_buf_sizes(problem)
    config = ConfigHeader.from_spec(
        spec,
        filename="generic_w4_qkv_rope_config_gen.h",
        namespace="tiiny::qkv::w4::gen",
        input_names=("Hidden", "Valid"),
        output_names=("QOut", "KOut", "VOut"),
        constants=(
            ("unsigned", "Rows", f"{problem.rows}u"),
            ("unsigned", "TileRows", f"{tile_rows}u"),
            (
                "unsigned",
                "NormBatchHeads",
                f"{min(max(problem.core_q_heads, problem.core_kv_heads), _NORM_BATCH_HEADS)}u",
            ),
            ("unsigned", "ContextLength", f"{problem.context_length}u"),
            ("unsigned", "HiddenSize", f"{problem.hidden_size}u"),
            ("unsigned", "NumHeads", f"{problem.num_heads}u"),
            ("unsigned", "NumKvHeads", f"{problem.num_kv_heads}u"),
            ("unsigned", "HeadDim", f"{problem.head_dim}u"),
            ("unsigned", "WeightBits", f"{problem.weight_bits}u"),
            ("float", "RmsNormEps", f"{problem.rms_norm_eps:.8e}f"),
            ("float", "QScale", f"{problem.resolved_q_scale:.8e}f"),
            ("bool", "VNorm", str(problem.v_norm).lower()),
            ("unsigned", "QExpOffset", f"{q_exp_off}u"),
            ("unsigned", "QSigOffset", f"{q_sig_off}u"),
            ("unsigned", "KExpOffset", f"{k_exp_off}u"),
            ("unsigned", "KSigOffset", f"{k_sig_off}u"),
            ("unsigned", "ScaleBufBytes", f"{exp_bytes + _SCALE_TAIL_BYTES}u"),
            ("unsigned", "ParamsBufBytes", f"{sig_bytes + _PARAMS_TAIL_BYTES}u"),
            ("unsigned", "ScaleTailBytes", f"{_SCALE_TAIL_BYTES}u"),
            ("unsigned", "ParamsTailBytes", f"{_PARAMS_TAIL_BYTES}u"),
            ("bool", "DoublePartial", "true"),
        ),
        sm=sm,
    )
    wtag = f"_w{problem.weight_bits}" if problem.weight_bits != 4 else ""
    vtag = "_vnorm" if problem.v_norm else ""
    return KernelPlan(
        spec,
        config=config,
        weight_layouts=weight_entries,
        variant=f"h{problem.hidden_size}_hq{problem.num_heads}_hk{problem.num_kv_heads}_d{problem.head_dim}_r{problem.rows}{vtag}{wtag}",
    )
