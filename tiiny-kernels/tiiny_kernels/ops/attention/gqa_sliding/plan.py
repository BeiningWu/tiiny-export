"""Problem, schedule, SM layout, and config header planning for GQA sliding-window attention."""

from __future__ import annotations

from dataclasses import dataclass

from ....kernel_op import KernelPlan
from ....spec import KernelSpecV2, Port
from ....xh2.config_gen import ConfigHeader
from ....xh2.resources import SM_LIMIT, SmLayout, sm_sequence
from ..profile import LUT_HEADER


_ALIGN = 64
_WORD = 16
_D = 256
_K_TILE = 256
_DEFAULT_Q_TILE = 256


def _align_up(value: int, align: int = _ALIGN) -> int:
    return (value + align - 1) // align * align


@dataclass(frozen=True)
class GqaSlidingProblem:
    """Logical geometry for dual-core KV-head-sharded mask-aware GQA attention (D=256)."""

    seq_len: int
    kv_len: int
    num_heads: int
    num_kv_heads: int
    head_dim: int = _D

    def __post_init__(self) -> None:
        if type(self.seq_len) is not int or not 1 <= self.seq_len <= 256:
            raise ValueError(f"seq_len must be in [1, 256], got {self.seq_len!r}")
        if type(self.kv_len) is not int or self.kv_len < _K_TILE or self.kv_len % _K_TILE != 0:
            raise ValueError(f"kv_len must be a positive multiple of {_K_TILE}, got {self.kv_len!r}")
        if type(self.num_kv_heads) is not int or self.num_kv_heads < 2 or self.num_kv_heads % 2 != 0:
            raise ValueError(f"num_kv_heads must be an even integer >= 2, got {self.num_kv_heads!r}")
        if type(self.num_heads) is not int or self.num_heads < self.num_kv_heads or self.num_heads % self.num_kv_heads:
            raise ValueError(
                f"num_heads ({self.num_heads}) must be a positive multiple of num_kv_heads ({self.num_kv_heads})"
            )
        if self.head_dim != _D:
            raise ValueError(f"head_dim must be {_D}, got {self.head_dim!r}")

    @property
    def group_size(self) -> int:
        return self.num_heads // self.num_kv_heads

    @property
    def core_kv_heads(self) -> int:
        return self.num_kv_heads // 2


@dataclass(frozen=True)
class GqaSlidingSchedule:
    """Query tile size for looping over seq_len within 4 MiB SM."""

    q_tile: int = _DEFAULT_Q_TILE

    def resolve_q_tile(self, problem: GqaSlidingProblem) -> int:
        qt = min(self.q_tile, problem.seq_len)
        if type(qt) is not int or not 1 <= qt <= 256:
            raise ValueError(f"q_tile must be in [1, 256], got {qt!r}")
        if problem.seq_len % qt != 0:
            raise ValueError(f"seq_len ({problem.seq_len}) must be divisible by q_tile ({qt})")
        return qt


def gqa_sliding_sm_layout(problem: GqaSlidingProblem, q_tile: int) -> SmLayout:
    real_q_rows = problem.group_size * q_tile
    q_rows = (real_q_rows + 3) // 4 * 4
    per_tile = q_rows // 4

    phases = ("attn",)
    items = (
        ("zero", 128),
        ("key_fp16", 64 * 512),
        ("key_fp16_1", 64 * 512),
        ("keys", 64 * 256),
        ("keys_transposed", 64 * 256),
        ("key_lanes", 64 * 256),
        ("val_fp16", 256 * 128),
        ("val_fp16_1", 256 * 128),
        ("val_trans", 64 * 128),
        ("val_pack", 64 * 64),
        ("values", 256 * 64),
        ("value_lanes", 256 * 64),
        ("query_fp16", _align_up(q_rows * 128)),
        ("packed_query", _align_up(q_rows * 64)),
        ("scores", _align_up(q_rows * 128)),
        ("rows", _align_up(per_tile * 512)),
        ("mask_buf", _align_up(per_tile * 512)),
        ("probs", _align_up(per_tile * 512)),
        ("packed_rows", _align_up(per_tile * 256)),
        ("packed_cols", _align_up(q_rows * 256)),
        ("output", _align_up(q_rows * 128)),
        ("pv_out", _align_up(q_rows * 128)),
        ("first_max", _align_up(per_tile * 64)),
        ("next_max", _align_up(per_tile * 64)),
        ("maximum", _align_up(per_tile * 64)),
        ("exp_delta", _align_up(per_tile * 64)),
        ("first_sum", _align_up(per_tile * 64)),
        ("next_sum", _align_up(per_tile * 64)),
        ("scaled_sum", _align_up(per_tile * 64)),
        ("total", _align_up(per_tile * 64)),
        ("inverse", _align_up(per_tile * 64)),
        ("factor", _align_up(per_tile * 64)),
        ("mask_cmp", _align_up(per_tile * 64)),
        ("all_factors", _align_up(q_rows * 64)),
    )
    layout = SmLayout(sm_sequence(0, phases, *items))
    if layout.high_water > SM_LIMIT:
        raise ValueError(f"GqaSlidingAttentionOp SM peak {layout.high_water} exceeds {SM_LIMIT} bytes")
    return layout


def build_gqa_sliding_plan(problem: GqaSlidingProblem, schedule: GqaSlidingSchedule) -> KernelPlan:
    q_tile = schedule.resolve_q_tile(problem)
    real_q_rows = problem.group_size * q_tile
    q_rows = (real_q_rows + 3) // 4 * 4
    spec = KernelSpecV2(
        name="gqa_sliding_attention",
        ncore=2,
        inputs=(
            Port((1, problem.num_heads, problem.seq_len, problem.head_dim), "128C", (1, 1, 1, 128)),
            Port((1, problem.num_kv_heads, problem.kv_len, problem.head_dim), "128C", (1, 1, 1, 128)),
            Port((1, problem.num_kv_heads, problem.kv_len, problem.head_dim), "128C", (1, 1, 1, 128)),
            Port((1, 1, problem.seq_len, problem.kv_len), "NativeLayout", (1, 1, 1, 1)),
        ),
        outputs=(Port((1, problem.seq_len, problem.num_heads * problem.head_dim), "128C", (1, 1, 128)),),
        lut_header=LUT_HEADER,
    )
    sm = gqa_sliding_sm_layout(problem, q_tile)
    config = ConfigHeader.from_spec(
        spec,
        filename="gqa_sliding_config_gen.h",
        namespace="tiiny::gqa_sliding::gen",
        input_names=("Query", "Key", "Value", "Mask"),
        output_names=("Output",),
        constants=(
            ("unsigned", "SeqLen", f"{problem.seq_len}u"),
            ("unsigned", "KvLen", f"{problem.kv_len}u"),
            ("unsigned", "NumHeads", f"{problem.num_heads}u"),
            ("unsigned", "NumKvHeads", f"{problem.num_kv_heads}u"),
            ("unsigned", "GroupSize", f"{problem.group_size}u"),
            ("unsigned", "HeadDim", f"{problem.head_dim}u"),
            ("unsigned", "QTile", f"{q_tile}u"),
            ("unsigned", "RealQRows", f"{real_q_rows}u"),
            ("unsigned", "QRows", f"{q_rows}u"),
        ),
        sm=sm,
    )
    return KernelPlan(
        spec,
        config=config,
        variant=f"s{problem.seq_len}_k{problem.kv_len}_hq{problem.num_heads}_hkv{problem.num_kv_heads}_qt{q_tile}",
    )
