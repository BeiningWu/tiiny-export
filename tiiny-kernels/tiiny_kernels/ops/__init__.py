"""Public operator entry points, KernelOp registry, and Craft binders."""

from importlib import import_module
from typing import TYPE_CHECKING

from ..kernel_op import KernelPlan, PlannedKernelOp
from ..xh2.craft import bind
from .add import AddOp, add
from .attention import (
    Cross128AttentionOp,
    D64AttentionOp,
    D256AttentionOp,
    D256SparseAttentionOp,
    PrefixKMeanFp16Op,
    PrefixPackFp16Op,
    RvvAttentionOp,
    SparseAttentionOp,
    SplitKvSparseAttentionOp,
    SplitMaskPrepareOp,
    TeAttentionOp,
    TiledAttentionOp,
    build_cross128_attention,
    build_d64_attention,
    build_d256_attention,
    build_d256_sparse_attention,
    build_prefix_k_mean_fp16,
    build_prefix_pack_fp16,
    build_sparse_attention,
    build_split_kv_sparse_attention,
    build_split_kv_tiled_attention,
    build_split_mask_prepare,
    build_tiled_attention,
    cross128_attention,
    d64_attention,
    d256_attention,
    d256_sparse_attention,
    flash_attention,
    prefix_k_mean_fp16,
    prefix_pack_fp16,
    rvv_attention,
    select_attention_op,
    single_window_attention,
    sparse_attention,
    split_kv_flash_attention,
    split_kv_sparse_attention,
    split_mask_prepare,
    te_attention,
    tiled_attention,
    try_select_attention_op,
)
from .base import KernelOp, create_op, get_op, list_ops, register_op
from .ffn import SwiGLUOp, swiglu
from .ffn.fused import (
    FusedSwiGLUOp,
    FusedSwiGLUProblem,
    FusedSwiGLUSchedule,
    ModulatedFusedSwiGLUOp,
    PostAttentionOp,
    fused_swiglu,
)
from .gather import GatherRowsOp, GatherRowsProblem, build_gather_rows, gather_rows
from .linear import (
    LinearOp,
    LinearPlan,
    LinearProblem,
    LinearSchedule,
    linear_512,
    pack_weights,
    resolve_linear,
    weight_bytes,
)
from .moe import ExpertOp, PrefillMoEOp, SmallBatchMoEOp
from .normalization import ResidualRMSNorm, ResidualRMSNormOp
from .qkv import PackedQKVOp
from .recurrent import GatedDeltaDecodeOp, GatedDeltaOutputOp, GatedDeltaPrefillOp, GatedDeltaThinOp


if TYPE_CHECKING:
    from . import experimental


def __getattr__(name: str):
    if name == "experimental":
        return import_module(".experimental", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


for _name, _op_cls in (
    ("add", AddOp),
    ("residual_rmsnorm", ResidualRMSNormOp),
    ("cross128_attention", Cross128AttentionOp),
    ("d64_attention", D64AttentionOp),
    ("d256_attention", D256AttentionOp),
    ("d256_sparse_attention", D256SparseAttentionOp),
    ("fused_swiglu", FusedSwiGLUOp),
    ("gather_rows", GatherRowsOp),
    ("gdr_decode", GatedDeltaDecodeOp),
    ("gdr_output", GatedDeltaOutputOp),
    ("gdr_prefill", GatedDeltaPrefillOp),
    ("gdr_thin", GatedDeltaThinOp),
    ("linear", LinearOp),
    ("modulated_fused_swiglu", ModulatedFusedSwiGLUOp),
    ("moe_expert", ExpertOp),
    ("packed_qkv", PackedQKVOp),
    ("post_attention", PostAttentionOp),
    ("prefix_k_mean_fp16", PrefixKMeanFp16Op),
    ("prefix_pack_fp16", PrefixPackFp16Op),
    ("prefill_moe", PrefillMoEOp),
    ("rvv_attention", RvvAttentionOp),
    ("small_batch_moe", SmallBatchMoEOp),
    ("sparse_attention", SparseAttentionOp),
    ("split_kv_sparse_attention", SplitKvSparseAttentionOp),
    ("split_mask_prepare", SplitMaskPrepareOp),
    ("swiglu", SwiGLUOp),
    ("te_attention", TeAttentionOp),
    ("tiled_attention", TiledAttentionOp),
):
    register_op(_name, _op_cls)


__all__ = [
    "ResidualRMSNorm",
    "ResidualRMSNormOp",
    "AddOp",
    "Cross128AttentionOp",
    "D64AttentionOp",
    "D256AttentionOp",
    "D256SparseAttentionOp",
    "ExpertOp",
    "FusedSwiGLUOp",
    "FusedSwiGLUProblem",
    "FusedSwiGLUSchedule",
    "GatedDeltaDecodeOp",
    "GatedDeltaOutputOp",
    "GatedDeltaPrefillOp",
    "GatedDeltaThinOp",
    "GatherRowsOp",
    "GatherRowsProblem",
    "KernelOp",
    "KernelPlan",
    "LinearOp",
    "LinearPlan",
    "LinearProblem",
    "LinearSchedule",
    "ModulatedFusedSwiGLUOp",
    "PackedQKVOp",
    "PlannedKernelOp",
    "PostAttentionOp",
    "PrefixKMeanFp16Op",
    "PrefixPackFp16Op",
    "PrefillMoEOp",
    "RvvAttentionOp",
    "SmallBatchMoEOp",
    "SparseAttentionOp",
    "SplitKvSparseAttentionOp",
    "SplitMaskPrepareOp",
    "SwiGLUOp",
    "TeAttentionOp",
    "TiledAttentionOp",
    "add",
    "bind",
    "build_cross128_attention",
    "build_d64_attention",
    "build_d256_attention",
    "build_d256_sparse_attention",
    "build_gather_rows",
    "build_prefix_k_mean_fp16",
    "build_prefix_pack_fp16",
    "build_sparse_attention",
    "build_split_kv_sparse_attention",
    "build_split_kv_tiled_attention",
    "build_split_mask_prepare",
    "build_tiled_attention",
    "create_op",
    "cross128_attention",
    "d64_attention",
    "d256_attention",
    "d256_sparse_attention",
    "experimental",
    "flash_attention",
    "fused_swiglu",
    "gather_rows",
    "get_op",
    "linear_512",
    "list_ops",
    "pack_weights",
    "prefix_k_mean_fp16",
    "prefix_pack_fp16",
    "register_op",
    "resolve_linear",
    "rvv_attention",
    "select_attention_op",
    "single_window_attention",
    "sparse_attention",
    "split_kv_flash_attention",
    "split_kv_sparse_attention",
    "split_mask_prepare",
    "swiglu",
    "te_attention",
    "tiled_attention",
    "try_select_attention_op",
    "weight_bytes",
]
