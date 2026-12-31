"""Public dense and sparse attention operators and Craft binders. Offline block generators remain lazy."""

from .binding import (
    cross128_attention,
    d64_attention,
    d256_attention,
    d256_sparse_attention,
    flash_attention,
    sparse_attention,
    split_kv_flash_attention,
    split_kv_sparse_attention,
)
from .causal import CausalDecodeOp, CausalPrefillOp
from .cross128 import Cross128AttentionOp, build_cross128_attention, cross128_ports
from .d64 import D64AttentionOp, build_d64_attention, d64_ports
from .d256 import (
    D256AttentionOp,
    D256SparseAttentionOp,
    build_d256_attention,
    build_d256_sparse_attention,
    d256_ports,
    d256_sparse_ports,
)
from .dispatch import select_attention_op, try_select_attention_op
from .fused_w4 import FusedW4AttentionOp, FusedW4AttnProblem, FusedW4AttnSchedule
from .gqa_sliding import GqaSlidingAttentionOp, GqaSlidingProblem, GqaSlidingSchedule
from .prefix import (
    PrefixKMeanFp16Op,
    PrefixPackFp16Op,
    SplitMaskPrepareOp,
    build_prefix_k_mean_fp16,
    build_prefix_pack_fp16,
    build_split_mask_prepare,
    prefix_k_mean_fp16,
    prefix_k_mean_ports,
    prefix_pack_fp16,
    prefix_pack_ports,
    split_mask_prepare,
    split_mask_prepare_ports,
)
from .profile import (
    DENSE,
    LUT_SHA256,
    MAX_CAPACITY,
    Q384_PROFILE,
    AttentionProfile,
    attention_ports,
    sparse_ports,
    sparse_score_grid,
    split_kv_ports,
    split_kv_sparse_ports,
)
from .qsa import QsaDecodeOp
from .qsa.block import QsaBlockOp
from .qsa.graph import QsaGraph
from .qsa.prefill import QsaPrefillOp
from .qsa.select import QsaSelectOp
from .rvv import RvvAttentionOp, rvv_attention
from .sparse import (
    SparseAttentionOp,
    SplitKvSparseAttentionOp,
    build_sparse_attention,
    build_split_kv_sparse_attention,
)
from .te import TeAttentionOp, te_attention
from .tiled import (
    TiledAttentionOp,
    build_split_kv_tiled_attention,
    build_tiled_attention,
    single_window_attention,
    tiled_attention,
)


AttentionProblem = AttentionProfile

__all__ = [
    "AttentionProblem",
    "AttentionProfile",
    "CausalDecodeOp",
    "CausalPrefillOp",
    "Cross128AttentionOp",
    "D64AttentionOp",
    "D256AttentionOp",
    "D256SparseAttentionOp",
    "DENSE",
    "FusedW4AttentionOp",
    "FusedW4AttnProblem",
    "FusedW4AttnSchedule",
    "GqaSlidingAttentionOp",
    "GqaSlidingProblem",
    "GqaSlidingSchedule",
    "LUT_SHA256",
    "MAX_CAPACITY",
    "PrefixKMeanFp16Op",
    "PrefixPackFp16Op",
    "Q384_PROFILE",
    "QsaBlockOp",
    "QsaDecodeOp",
    "QsaGraph",
    "QsaPrefillOp",
    "QsaSelectOp",
    "RvvAttentionOp",
    "SparseAttentionOp",
    "SplitKvSparseAttentionOp",
    "SplitMaskPrepareOp",
    "TeAttentionOp",
    "TiledAttentionOp",
    "attention_ports",
    "build_cross128_attention",
    "build_d64_attention",
    "build_d256_attention",
    "build_d256_sparse_attention",
    "build_prefix_k_mean_fp16",
    "build_prefix_pack_fp16",
    "build_sparse_attention",
    "build_split_kv_sparse_attention",
    "build_split_kv_tiled_attention",
    "build_split_mask_prepare",
    "build_tiled_attention",
    "cross128_attention",
    "cross128_ports",
    "d64_attention",
    "d64_ports",
    "d256_attention",
    "d256_ports",
    "d256_sparse_attention",
    "d256_sparse_ports",
    "flash_attention",
    "prefix_k_mean_fp16",
    "prefix_k_mean_ports",
    "prefix_pack_fp16",
    "prefix_pack_ports",
    "rvv_attention",
    "select_attention_op",
    "single_window_attention",
    "sparse_attention",
    "sparse_ports",
    "sparse_score_grid",
    "split_kv_flash_attention",
    "split_kv_ports",
    "split_kv_sparse_attention",
    "split_kv_sparse_ports",
    "split_mask_prepare",
    "split_mask_prepare_ports",
    "te_attention",
    "tiled_attention",
    "try_select_attention_op",
]
