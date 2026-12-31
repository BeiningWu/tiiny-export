"""Problem, schedule, SM layout, and config header planning for fused W4 whole attention."""

from __future__ import annotations

from dataclasses import dataclass

from ....kernel_op import KernelPlan
from ....spec import KernelSpecV2, Port
from ....weights import SSFP
from ....xh2.config_gen import ConfigHeader
from ....xh2.linear import MANTISSA_PAGE_BYTES, RING_SLOTS, SLOT_BYTES, TILES_PER_CORE, validate_w4_hidden_size
from ....xh2.resources import SmAllocation, SmCapacityError, SmLayout, sm_sequence
from ....xh2.weights import WeightLayout
from ..profile import LUT_HEADER


_ALIGN = 64
_PARAMS_TAIL_BYTES = 256
_SCALE_TAIL_BYTES = 128
_PARTIAL_BYTES_PER_ROW = 256
_NORM_BATCH_HEADS = 4
_K_TILE = 256


def _align_up(value: int, align: int = _ALIGN) -> int:
    return (value + align - 1) // align * align


@dataclass(frozen=True)
class FusedW4AttnProblem:
    """Logical geometry for dual-core head-sharded fused W4 whole attention."""

    rows: int
    context_length: int
    hidden_size: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rms_norm_eps: float = 1e-6
    q_scale: float | None = None
    v_norm: bool = False
    post_attn_norm: bool = False
    add_residual: bool = True
    cache_hmfp: bool = False
    sliding_window: int = 0
    fuse_post_norm_router: bool = False
    fuse_gemma4_router: bool = False
    num_experts: int = 0
    weight_bits: int = 4
    router_weight_bits: int | None = None

    def __post_init__(self) -> None:
        if type(self.rows) is not int or self.rows not in (1, 256):
            raise ValueError(f"rows must be 1 or 256, got {self.rows!r}")
        if type(self.context_length) is not int or self.context_length < _K_TILE or self.context_length % _K_TILE != 0:
            raise ValueError(f"context_length must be a positive multiple of {_K_TILE}")
        validate_w4_hidden_size(self.hidden_size)
        if type(self.head_dim) is not int or self.head_dim not in (128, 256):
            raise ValueError(f"head_dim must be 128 or 256, got {self.head_dim!r}")
        if type(self.num_heads) is not int or self.num_heads < 2 or self.num_heads % 2 != 0:
            raise ValueError("num_heads must be an even integer >= 2")
        if type(self.num_kv_heads) is not int or self.num_kv_heads < 2 or self.num_kv_heads % 2 != 0:
            raise ValueError("num_kv_heads must be an even integer >= 2")
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        if self.core_q_width % 256 != 0 or self.core_kv_width % 256 != 0:
            raise ValueError("per-core Q and KV widths must be multiples of 256")
        if self.core_q_width != 2048:
            raise ValueError(f"o_proj currently requires core_q_width == 2048 (32 K-groups), got {self.core_q_width}")
        if type(self.sliding_window) is not int or self.sliding_window < 0:
            raise ValueError("sliding_window must be >= 0")
        if self.fuse_post_norm_router and self.fuse_gemma4_router:
            raise ValueError("fuse_post_norm_router and fuse_gemma4_router are mutually exclusive")
        if type(self.cache_hmfp) is not bool:
            raise ValueError("cache_hmfp must be a bool")
        if self.head_dim == 256 and self.cache_hmfp:
            raise ValueError("head_dim=256 requires FP16 KV caches")
        if self.head_dim == 256 and not self.sliding_window:
            raise ValueError("head_dim=256 requires a positive sliding_window")
        if self.head_dim == 128 and self.sliding_window:
            raise ValueError("head_dim=128 supports full causal attention only, set sliding_window=0")
        if self.fuse_post_norm_router:
            if self.hidden_size != 2048 or type(self.num_experts) is not int or self.num_experts != 128:
                raise ValueError("fuse_post_norm_router requires hidden_size=2048 and num_experts=128")
            if self.post_attn_norm:
                raise ValueError("post_attn_norm and fuse_post_norm_router are mutually exclusive")
        if self.fuse_gemma4_router:
            if self.rows != 1:
                raise ValueError("fuse_gemma4_router currently requires rows == 1")
            if self.hidden_size != 2816 or type(self.num_experts) is not int or self.num_experts != 128:
                raise ValueError("fuse_gemma4_router requires hidden_size=2816 and num_experts=128")
        if self.rms_norm_eps <= 0:
            raise ValueError("rms_norm_eps must be positive")
        if type(self.weight_bits) is not int or not 4 <= self.weight_bits <= 8:
            raise ValueError(f"weight_bits must be an integer in [4, 8], got {self.weight_bits!r}")
        if self.router_weight_bits is not None and (
            type(self.router_weight_bits) is not int or not 4 <= self.router_weight_bits <= 8
        ):
            raise ValueError(f"router_weight_bits must be an integer in [4, 8], got {self.router_weight_bits!r}")
        _ = self.weight_layouts

    @property
    def resolved_q_scale(self) -> float:
        return (self.head_dim**-0.5) if self.q_scale is None else float(self.q_scale)

    @property
    def group_size(self) -> int:
        return self.num_heads // self.num_kv_heads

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
    def o_k_groups(self) -> int:
        return self.q_width // 64

    @property
    def aligned_mask_len(self) -> int:
        if self.sliding_window == 0:
            return 0
        return (self.sliding_window + self.rows - 1 + 15) // 16 * 16

    @property
    def resolved_router_weight_bits(self) -> int:
        return self.weight_bits if self.router_weight_bits is None else self.router_weight_bits

    @property
    def weight_layouts(self) -> dict[str, WeightLayout]:
        wq = SSFP(self.weight_bits)
        layouts = {
            "q_proj": WeightLayout.linear_w4(self.hidden_size, self.q_width, quant=wq),
            "k_proj": WeightLayout.linear_w4(self.hidden_size, self.kv_width, quant=wq),
            "v_proj": WeightLayout.linear_w4(self.hidden_size, self.kv_width, quant=wq),
            "o_proj": WeightLayout.linear_w4(self.q_width, self.hidden_size, quant=wq),
        }
        if self.fuse_post_norm_router or self.fuse_gemma4_router:
            rq = SSFP(self.resolved_router_weight_bits)
            layouts["router_proj"] = WeightLayout.linear_w4(self.hidden_size, self.num_experts, quant=rq)
        return layouts


@dataclass(frozen=True)
class FusedW4AttnSchedule:
    """Query-row tiling for the attention stage."""

    q_tile: int = 0  # 0 selects the tile from the per-KV-head query count.

    def resolve_q_tile(self, problem: FusedW4AttnProblem) -> int:
        return self.resolve_layout(problem)[0]

    def resolve_layout(self, problem: FusedW4AttnProblem) -> tuple[int, SmLayout]:
        """Shrink only automatically selected query tiles on SM exhaustion."""
        if type(self.q_tile) is not int or self.q_tile < 0:
            raise ValueError("q_tile must be a nonnegative integer")
        if problem.rows == 1:
            return 1, fused_w4_attn_sm_layout(problem, 1)
        default = 128 if problem.head_dim == 256 else problem.rows
        qt = self.q_tile or min(default, 256 // problem.group_size)
        if problem.rows % qt != 0:
            raise ValueError(f"rows ({problem.rows}) must be divisible by q_tile ({qt})")
        # qt_pack_word uses two mantissa pages with four packed Q tiles per page.
        if qt < problem.rows and (problem.rows // qt > 8 or 4 * qt * problem.group_size * 64 > MANTISSA_PAGE_BYTES):
            raise ValueError("q_tile exceeds the packed Q slot count or mantissa page capacity")
        while True:
            try:
                return qt, fused_w4_attn_sm_layout(problem, qt)
            except SmCapacityError:
                if self.q_tile or problem.rows // qt == 8:
                    raise
                qt //= 2


def _scale_buf_sizes(problem: FusedW4AttnProblem) -> tuple[int, int]:
    max_qkv_blocks = max(problem.core_q_width, problem.core_kv_width) // 256
    qkv_exp = max_qkv_blocks * 2 * problem.k_groups * 32
    o_exp = (problem.hidden_size // 128) * 16 * 32
    exp_bytes = _align_up(max(qkv_exp, o_exp), 64)
    return exp_bytes, exp_bytes * 2


def fused_w4_attn_sm_layout(problem: FusedW4AttnProblem, q_tile: int) -> SmLayout:
    rows = problem.rows
    h_row_bytes = problem.hidden_size * 2 // TILES_PER_CORE
    in_pack_bytes = problem.hidden_size // TILES_PER_CORE
    o_in_pack_bytes = problem.core_q_width // TILES_PER_CORE
    q_row_bytes = problem.core_q_width * 2 // TILES_PER_CORE
    kv_row_bytes = problem.core_kv_width * 2 // TILES_PER_CORE
    d_tile_bytes = problem.head_dim * 2 // TILES_PER_CORE
    batch_heads = min(max(problem.core_q_heads, problem.core_kv_heads), _NORM_BATCH_HEADS)
    norm_scratch_bytes = 4 * (batch_heads * rows) * 64
    rope_tmp_bytes = batch_heads * rows * d_tile_bytes if problem.head_dim == 128 else 64
    exp_bytes, sig_bytes = _scale_buf_sizes(problem)
    exp_buf = exp_bytes + _SCALE_TAIL_BYTES
    sig_buf = sig_bytes + _PARAMS_TAIL_BYTES

    # Query packs reuse the mantissa areas of slots 0 and 1. Their WB records stay live.
    real_q_rows = problem.group_size * q_tile
    q_rows = (real_q_rows + 3) // 4 * 4
    per_tile = q_rows // 4

    w4_phases = ("qkv", "oproj")
    slots = tuple(SmAllocation(f"slot{i}", i * SLOT_BYTES, SLOT_BYTES, phases=w4_phases) for i in range(RING_SLOTS))
    scales = sm_sequence(
        RING_SLOTS * SLOT_BYTES,
        w4_phases,
        ("scale0", exp_buf),
        ("params0", sig_buf),
        ("scale1", exp_buf),
        ("params1", sig_buf),
    )
    arena_end = _align_up(scales[-1].end)

    # Attention scratchpad in [arena_end, act_base) — unified C64C (K=4) buffers for both D=128 and D=256.
    seg_blocks = 4 if (problem.head_dim == 128 and rows == 256) else 1
    seg_len = seg_blocks * _K_TILE
    kv_elem_b = 1 if problem.cache_hmfp else 2
    attn_items = [
        ("attn_zero", 128),
        ("attn_key_raw", _align_up(64 * problem.head_dim * kv_elem_b)),
        ("attn_val_raw", _align_up(256 * 128)),
        ("attn_keys", _align_up(64 * 256)),
        ("attn_keys_t", _align_up(64 * 256)),
        ("attn_k_lanes", _align_up(seg_blocks * 64 * 256)),
        ("attn_val_trans", _align_up(64 * 128)),
        ("attn_val_pack", _align_up(64 * 64)),
        ("attn_values", _align_up(seg_len * 64)),
        ("attn_v_lanes", _align_up(seg_len * 64)),
        ("attn_q_pack", _align_up(q_rows * 64)),
        ("attn_scores", _align_up(q_rows * seg_blocks * 128)),
        ("attn_scores1", _align_up(q_rows * seg_blocks * 128)),
        *(
            (
                ("attn_scores2", _align_up(q_rows * seg_blocks * 128)),
                ("attn_scores3", _align_up(q_rows * seg_blocks * 128)),
            )
            if seg_blocks > 1
            else ()
        ),
        ("attn_rows", _align_up(per_tile * seg_len * 2)),
        ("attn_mask_buf", 64),
        ("attn_probs", _align_up(per_tile * seg_len * 2)),
        ("attn_p_rows", _align_up(per_tile * seg_len)),
        ("attn_p_cols", _align_up(q_rows * seg_len)),
        ("attn_out_tile", _align_up(q_rows * 128)),
        ("attn_pv_out", _align_up(q_rows * 128)),
        ("attn_fmax", _align_up(per_tile * 64)),
        ("attn_nmax", _align_up(per_tile * 64)),
        ("attn_max", _align_up(per_tile * 64)),
        ("attn_expd", _align_up(per_tile * 64)),
        ("attn_fsum", _align_up(per_tile * 64)),
        ("attn_nsum", _align_up(per_tile * 64)),
        ("attn_ssum", _align_up(per_tile * 64)),
        ("attn_tot", _align_up(per_tile * 64)),
        ("attn_inv", _align_up(per_tile * 64)),
        ("attn_fac", _align_up(per_tile * 64)),
        ("attn_cmp", _align_up(per_tile * 64)),
        ("attn_all_f", _align_up(q_rows * 64)),
    ]
    attn_allocs = sm_sequence(arena_end, ("attn",), *attn_items)
    act_base = _align_up(attn_allocs[-1].end)

    raw_bytes = _align_up(rows * max(h_row_bytes, q_row_bytes))
    in_bytes = _align_up(rows * max(in_pack_bytes, o_in_pack_bytes))
    partial_bytes = _align_up(rows * _PARTIAL_BYTES_PER_ROW)
    q_bytes = _align_up(rows * max(q_row_bytes, h_row_bytes))
    kv_bytes = _align_up(rows * kv_row_bytes)
    rope_bytes = _align_up(rows * d_tile_bytes)
    h_w_bytes = _align_up(h_row_bytes)
    d_w_bytes = _align_up(d_tile_bytes)

    raw_off = act_base
    in_off = raw_off + raw_bytes
    partial_off = in_off + in_bytes
    q_off = partial_off + 2 * partial_bytes
    k_off = q_off + q_bytes
    v_off = k_off + kv_bytes
    rope_tmp_off = v_off + kv_bytes
    cos_off = rope_tmp_off + _align_up(rope_tmp_bytes)
    sin_off = cos_off + rope_bytes
    in_w_off = sin_off + rope_bytes
    q_w_off = in_w_off + h_w_bytes
    k_w_off = q_w_off + d_w_bytes
    post_w_off = k_w_off + d_w_bytes
    norm_scr_off = post_w_off + (h_w_bytes if (problem.post_attn_norm or problem.fuse_post_norm_router) else 0)
    # Optional router scratch lives in oproj phase (after norm_scr).
    router_off = norm_scr_off + norm_scratch_bytes
    has_router = problem.fuse_post_norm_router or problem.fuse_gemma4_router
    router_bytes = _align_up(rows * max(128, problem.num_experts) * 2 // TILES_PER_CORE) if has_router else 0
    g4_pre_off = router_off + router_bytes
    g4_pre_bytes = h_w_bytes if problem.fuse_gemma4_router else 0
    g4_scale_off = g4_pre_off + g4_pre_bytes
    g4_scale_bytes = h_w_bytes if problem.fuse_gemma4_router else 0
    g4_save_off = g4_scale_off + g4_scale_bytes
    g4_save_bytes = _align_up(rows * h_row_bytes) if problem.fuse_gemma4_router else 0
    residual_off = g4_save_off + g4_save_bytes
    residual_bytes = _align_up(rows * h_row_bytes) if (problem.add_residual and rows > 1) else 0

    all_p = ("qkv", "attn", "oproj")
    regions = [
        *slots,
        *scales,
        *attn_allocs,
        SmAllocation("raw", raw_off, raw_bytes, phases=all_p),
        SmAllocation("input", in_off, in_bytes, phases=w4_phases),
        SmAllocation("partial", partial_off, 2 * partial_bytes, phases=w4_phases),
        SmAllocation("q_buf", q_off, q_bytes, phases=all_p),
        SmAllocation("k_buf", k_off, kv_bytes, phases=("qkv", "attn")),
        SmAllocation("v_buf", v_off, kv_bytes, phases=("qkv", "attn")),
        SmAllocation("rope_tmp", rope_tmp_off, _align_up(rope_tmp_bytes), phases=("qkv",)),
        SmAllocation("cos_buf", cos_off, rope_bytes, phases=("qkv",)),
        SmAllocation("sin_buf", sin_off, rope_bytes, phases=("qkv",)),
        SmAllocation("input_norm_w", in_w_off, h_w_bytes, phases=("qkv",)),
        SmAllocation("q_norm_w", q_w_off, d_w_bytes, phases=("qkv",)),
        SmAllocation("k_norm_w", k_w_off, d_w_bytes, phases=("qkv",)),
        SmAllocation("norm_scratch", norm_scr_off, norm_scratch_bytes, phases=("qkv", "oproj")),
    ]
    if problem.post_attn_norm or problem.fuse_post_norm_router:
        regions.append(SmAllocation("post_norm_w", post_w_off, h_w_bytes, phases=all_p))
    if has_router:
        regions.append(SmAllocation("router_buf", router_off, router_bytes, phases=("oproj",)))
    if problem.fuse_gemma4_router:
        regions.append(SmAllocation("pre_ffn2_norm_w", g4_pre_off, g4_pre_bytes, phases=all_p))
        regions.append(SmAllocation("router_scale_w", g4_scale_off, g4_scale_bytes, phases=all_p))
        regions.append(SmAllocation("attended_save", g4_save_off, g4_save_bytes, phases=("oproj",)))
    if problem.add_residual and rows > 1:
        regions.append(SmAllocation("residual", residual_off, residual_bytes, phases=all_p))

    return SmLayout(tuple(regions), completed_before=(("qkv", "attn"), ("attn", "oproj")))


def build_fused_w4_attn_plan(problem: FusedW4AttnProblem, schedule: FusedW4AttnSchedule) -> KernelPlan:
    q_tile, sm = schedule.resolve_layout(problem)
    layouts = problem.weight_layouts
    ql, kl, vl, ol = layouts["q_proj"], layouts["k_proj"], layouts["v_proj"], layouts["o_proj"]
    _, (_, q_exp_off, _), (_, q_sig_off, _) = ql.segments
    _, (_, k_exp_off, _), (_, k_sig_off, _) = kl.segments
    _, (_, o_exp_off, _), (_, o_sig_off, _) = ol.segments

    hidden_port = Port((1, problem.rows, problem.hidden_size), "128C", (1, 1, 128))
    if problem.cache_hmfp:
        k_cache_port = Port(
            (1, problem.num_kv_heads, problem.context_length, problem.head_dim),
            "128C",
            (1, 1, 1, 128),
            dtype="int8",
            axis=3,
            cache_role="k",
        )
        v_cache_port = Port(
            (1, problem.num_kv_heads, problem.context_length, problem.head_dim),
            "128C",
            (1, 1, 1, 128),
            dtype="int8",
            axis=2,
            cache_role="v",
        )
    else:
        kv_fp16 = Port((1, problem.num_kv_heads, problem.context_length, problem.head_dim), "128C", (1, 1, 1, 128))
        k_cache_port = kv_fp16
        v_cache_port = kv_fp16
    len_port = Port((1,), "64C", (64,), dtype="int32")

    inputs: list[Port] = [hidden_port, k_cache_port, v_cache_port]
    input_names = ["Hidden", "KCache", "VCache"]
    if problem.cache_hmfp:
        # Only the open time group needs lossless history across prefill and decode.
        tail_shape = (1, problem.num_kv_heads, 64, problem.head_dim)
        inputs.append(Port(tail_shape, "128C", (1, 1, 1, 128), cache_role="v_tail"))
        input_names.append("VTail")
    writable_inputs = tuple(range(1, len(inputs)))
    inputs.extend((len_port, len_port))
    input_names.extend(("Valid", "Current"))
    if problem.sliding_window > 0:
        inputs.append(Port((1, 1, problem.rows, problem.aligned_mask_len), "NativeLayout", (1, 1, 1, 1)))
        input_names.append("Mask")

    outputs: list[Port] = [hidden_port]
    output_names: list[str] = ["Output"]
    if problem.fuse_post_norm_router:
        outputs.append(hidden_port)
        outputs.append(Port((1, problem.rows, problem.num_experts), "128C", (1, 1, 128)))
        output_names.extend(("Normalized", "Probs"))
    elif problem.fuse_gemma4_router:
        outputs.append(hidden_port)
        outputs.append(Port((1, problem.rows, problem.num_experts), "128C", (1, 1, 128)))
        output_names.extend(("MoeHidden", "Probs"))

    weights: list[tuple[str, Port]] = [
        ("input_norm", Port((problem.hidden_size,), "128C", (128,), "float16")),
        ("q_proj", ql.port),
        ("k_proj", kl.port),
        ("v_proj", vl.port),
        ("o_proj", ol.port),
        ("q_norm", Port((problem.head_dim,), "128C", (128,), "float16")),
        ("k_norm", Port((problem.head_dim,), "128C", (128,), "float16")),
        ("cos_table", Port((problem.context_length, problem.head_dim), "128C", (1, 128), "float16")),
        ("sin_table", Port((problem.context_length, problem.head_dim), "128C", (1, 128), "float16")),
    ]
    weight_fps: list[tuple[str, str]] = [(r, layouts[r].fingerprint) for r in ("q_proj", "k_proj", "v_proj", "o_proj")]
    weight_entries: list[tuple[str, WeightLayout]] = [(r, layouts[r]) for r in ("q_proj", "k_proj", "v_proj", "o_proj")]

    if problem.post_attn_norm:
        weights.append(("post_attn_norm", Port((problem.hidden_size,), "128C", (128,), "float16")))
    if problem.fuse_post_norm_router:
        rl = layouts["router_proj"]
        weights.append(("post_norm", Port((problem.hidden_size,), "128C", (128,), "float16")))
        weights.append(("router_proj", rl.port))
        weight_fps.append(("router_proj", rl.fingerprint))
        weight_entries.append(("router_proj", rl))
    if problem.fuse_gemma4_router:
        rl = layouts["router_proj"]
        weights.append(("pre_ffn2_norm", Port((problem.hidden_size,), "128C", (128,), "float16")))
        weights.append(("router_scale", Port((problem.hidden_size,), "128C", (128,), "float16")))
        weights.append(("router_proj", rl.port))
        weight_fps.append(("router_proj", rl.fingerprint))
        weight_entries.append(("router_proj", rl))

    ws = Port((1, problem.rows, problem.hidden_size), "NativeLayout", (1, 1, 1))
    spec = KernelSpecV2(
        name="fused_w4_attention",
        ncore=2,
        inputs=tuple(inputs),
        outputs=tuple(outputs),
        weights=tuple(weights),
        weight_layouts=tuple(weight_fps),
        workspaces=(ws,),
        writable_inputs=writable_inputs,
        lut_header=LUT_HEADER,
    )
    exp_bytes, sig_bytes = _scale_buf_sizes(problem)
    has_router = problem.fuse_post_norm_router or problem.fuse_gemma4_router
    router_exp_off = layouts["router_proj"].segments[1][1] if has_router else 0
    router_sig_off = layouts["router_proj"].segments[2][1] if has_router else 0

    real_q_rows = problem.group_size * q_tile
    q_rows = (real_q_rows + 3) // 4 * 4
    seg_blocks = 4 if (problem.head_dim == 128 and problem.rows == 256) else 1
    config = ConfigHeader.from_spec(
        spec,
        filename="fused_w4_attn_config_gen.h",
        namespace="tiiny::attn::fused_w4::gen",
        input_names=tuple(input_names),
        output_names=tuple(output_names),
        workspace_names=("Workspace",),
        constants=(
            ("unsigned", "Rows", f"{problem.rows}u"),
            ("unsigned", "QTile", f"{q_tile}u"),
            ("unsigned", "RealQRows", f"{real_q_rows}u"),
            ("unsigned", "QRows", f"{q_rows}u"),
            ("unsigned", "SegBlocks", f"{seg_blocks}u"),
            (
                "unsigned",
                "NormBatchHeads",
                f"{min(max(problem.core_q_heads, problem.core_kv_heads), _NORM_BATCH_HEADS)}u",
            ),
            ("unsigned", "ContextLength", f"{problem.context_length}u"),
            ("unsigned", "SlidingWindow", f"{problem.sliding_window}u"),
            ("unsigned", "AlignedMaskLen", f"{problem.aligned_mask_len}u"),
            ("unsigned", "HiddenSize", f"{problem.hidden_size}u"),
            ("unsigned", "NumHeads", f"{problem.num_heads}u"),
            ("unsigned", "NumKvHeads", f"{problem.num_kv_heads}u"),
            ("unsigned", "GroupSize", f"{problem.group_size}u"),
            ("unsigned", "HeadDim", f"{problem.head_dim}u"),
            ("unsigned", "NumExperts", f"{problem.num_experts}u"),
            ("unsigned", "WeightBits", f"{problem.weight_bits}u"),
            ("unsigned", "RouterWeightBits", f"{problem.resolved_router_weight_bits}u"),
            ("float", "RmsNormEps", f"{problem.rms_norm_eps:.8e}f"),
            ("float", "QScale", f"{problem.resolved_q_scale:.8e}f"),
            ("bool", "VNorm", str(problem.v_norm).lower()),
            ("bool", "PostAttnNorm", str(problem.post_attn_norm).lower()),
            ("bool", "AddResidual", str(problem.add_residual).lower()),
            ("bool", "CacheHmfp", str(problem.cache_hmfp).lower()),
            ("bool", "FusePostNormRouter", str(problem.fuse_post_norm_router).lower()),
            ("bool", "FuseGemma4Router", str(problem.fuse_gemma4_router).lower()),
            ("float", "RouterRootInv", f"{problem.hidden_size**-0.5:.8e}f"),
            ("bool", "DoublePartial", "true"),
            ("unsigned", "QExpOffset", f"{q_exp_off}u"),
            ("unsigned", "QSigOffset", f"{q_sig_off}u"),
            ("unsigned", "KExpOffset", f"{k_exp_off}u"),
            ("unsigned", "KSigOffset", f"{k_sig_off}u"),
            ("unsigned", "OExpOffset", f"{o_exp_off}u"),
            ("unsigned", "OSigOffset", f"{o_sig_off}u"),
            ("unsigned", "RouterExpOffset", f"{router_exp_off}u"),
            ("unsigned", "RouterSigOffset", f"{router_sig_off}u"),
            ("unsigned", "ScaleBufBytes", f"{exp_bytes + _SCALE_TAIL_BYTES}u"),
            ("unsigned", "ParamsBufBytes", f"{sig_bytes + _PARAMS_TAIL_BYTES}u"),
            ("unsigned", "ScaleTailBytes", f"{_SCALE_TAIL_BYTES}u"),
            ("unsigned", "ParamsTailBytes", f"{_PARAMS_TAIL_BYTES}u"),
        ),
        sm=sm,
    )
    tags = []
    if problem.cache_hmfp:
        tags.append("hmfp")
    if problem.sliding_window:
        tags.append(f"w{problem.sliding_window}")
    if problem.v_norm:
        tags.append("vn")
    if problem.post_attn_norm:
        tags.append("pn")
    if problem.fuse_post_norm_router:
        tags.append(f"rt{problem.num_experts}")
    if problem.fuse_gemma4_router:
        tags.append(f"g4rt{problem.num_experts}")
    if problem.weight_bits != 4:
        tags.append(f"w{problem.weight_bits}")
    if has_router and problem.resolved_router_weight_bits != problem.weight_bits:
        tags.append(f"rw{problem.resolved_router_weight_bits}")
    suffix = ("_" + "_".join(tags)) if tags else ""
    return KernelPlan(
        spec,
        config=config,
        weight_layouts=tuple(weight_entries),
        variant=f"h{problem.hidden_size}_hq{problem.num_heads}_hk{problem.num_kv_heads}_d{problem.head_dim}_r{problem.rows}_c{problem.context_length}{suffix}",
    )
