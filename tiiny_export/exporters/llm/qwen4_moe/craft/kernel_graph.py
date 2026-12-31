"""tiiny-kernels operators, Craft boundary adapters, and packed MoE helpers for Qwen4-MoE."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import tiiny_ir as tir

from tiiny_craft import (
    CheckpointBinding,
    DynamicSlice,
    Normalization,
    RoPE,
    Tensor,
    TensorTransform,
    add,
    concat,
    exp,
    mul,
    nn,
    reshape,
    softmax,
    transpose,
)
from tiiny_craft.ops.tensor import Slice
from tiiny_craft.weights import HMFP
from tiiny_craft.weights.registry import BindingRegistry, QuantizationWeight
from tiiny_export.exporters.common.craft.packed import PackedWeight

from .model import (
    CachePorts,
    GDNCachePorts,
    Qwen4MoeAttention,
    Qwen4MoeCraftConfig,
    Qwen4MoeDepthwiseConvTail,
    Qwen4MoeGatedResidual,
    Qwen4MoeHead,
    Qwen4MoeLinearAttention,
    Qwen4MoePLEBlock,
    Qwen4MoeRMSNorm,
    Qwen4MoeRope,
    Qwen4MoeSharedExpert,
    Qwen4MoeShortlistHead,
    Qwen4MoeSparseMLP,
    Qwen4MoeStreamExpand,
    _activation,
)


if TYPE_CHECKING:
    from tiiny_export.exporters.llm.qwen4_moe.craft.graph import Qwen4MoeBuild, Qwen4MoeGraph
    from tiiny_kernels.ops import KernelOp
    from tiiny_kernels.spec import KernelSpec, KernelSpecV2
    from tiiny_kernels.xh2.weights import WeightLayout


MOE_DECODE_ROWS = (1, 2, 4, 8)
MOE_PREFILL_ROWS = (256, 512, 1024, 2048, 4096)
MOE_SUPPORTED_ROWS = MOE_DECODE_ROWS + MOE_PREFILL_ROWS
CAUSAL_CAPACITY = 2048
CAUSAL_SUPPORTED_ROWS = (1, 256)
QSA_CAPACITY = 8192
QSA_SUPPORTED_ROWS = (1, 256)


def supports_moe(config: Qwen4MoeCraftConfig, precision: Any, sequence_length: int) -> tuple[bool, str]:
    if sequence_length not in MOE_SUPPORTED_ROWS:
        return False, f"sequence_length={sequence_length} not in {MOE_SUPPORTED_ROWS}"
    if config.hidden_size != 2048:
        return False, f"requires hidden_size=2048, got {config.hidden_size}"
    if config.num_experts != 256 or config.num_experts_per_tok != 8:
        return False, f"requires 256 experts top-8, got {config.num_experts} top-{config.num_experts_per_tok}"
    if config.moe_intermediate_size != 512 or config.intermediate_size != 512:
        return False, (
            f"requires moe/shared intermediate=512, got {config.moe_intermediate_size}/{config.intermediate_size}"
        )
    if precision.moe_weights not in (4, 8) or precision.ffn_weights not in (4, 8):
        return False, (
            f"requires moe_weights and ffn_weights in (4, 8), "
            f"got moe={precision.moe_weights}/ffn={precision.ffn_weights}"
        )
    return True, "supported"


def supports_gdn_decode(config: Qwen4MoeCraftConfig, sequence_length: int) -> tuple[bool, str]:
    if sequence_length != 1:
        return False, "requires decode sequence_length=1"
    if (
        config.linear_num_key_heads != 16
        or config.linear_num_value_heads != 32
        or config.linear_key_head_dim != 128
        or config.linear_value_head_dim != 128
    ):
        return False, "requires 16 K heads, 32 V heads, head_dim=128"
    return True, "supported"


def supports_qsa(config: Qwen4MoeCraftConfig, context_length: int, sequence_length: int) -> tuple[bool, str]:
    if context_length != QSA_CAPACITY:
        return False, f"requires context_length={QSA_CAPACITY}, got {context_length}"
    if sequence_length not in QSA_SUPPORTED_ROWS:
        return False, f"sequence_length={sequence_length} not in {QSA_SUPPORTED_ROWS}"
    if not config.has_qsa_indexer:
        return False, "checkpoint config does not declare QSA indexer (4 heads, 1 kv head, dim 128, ratio 4)"
    if (
        config.num_attention_heads != 16
        or config.num_key_value_heads != 2
        or config.head_dim != 256
        or config.rotary_dim != 64
    ):
        return False, "requires 16 Q heads, 2 KV heads, head_dim=256, rotary_dim=64"
    return True, "supported"


def supports_causal_attention(
    config: Qwen4MoeCraftConfig, context_length: int, sequence_length: int
) -> tuple[bool, str]:
    if context_length != CAUSAL_CAPACITY:
        return False, f"requires context_length={CAUSAL_CAPACITY}, got {context_length}"
    if sequence_length not in CAUSAL_SUPPORTED_ROWS:
        return False, f"sequence_length={sequence_length} not in {CAUSAL_SUPPORTED_ROWS}"
    if (
        config.num_attention_heads != 16
        or config.num_key_value_heads != 2
        or config.head_dim != 256
        or config.rotary_dim != 64
    ):
        return False, "requires 16 Q heads, 2 KV heads, head_dim=256, rotary_dim=64"
    return True, "supported"


def moe_op(rows: int, *, moe_bits: int = 4, shared_bits: int = 8) -> KernelOp:
    from tiiny_kernels.ops.moe import PrefillMoEOp, SmallBatchMoEOp
    from tiiny_kernels.weights import SSFP

    routed_q = SSFP(moe_bits)
    shared_q = SSFP(shared_bits)
    if rows in MOE_DECODE_ROWS:
        return SmallBatchMoEOp(
            rows,
            wb_order=True,
            prefetch=True,
            routed_quant=routed_q,
            shared_quant=shared_q,
            shared_schedule="overlap",
        )
    if rows == 256:
        schedule = "balanced" if (moe_bits == 4 and shared_bits == 4) else "grouped"
        return PrefillMoEOp(256, schedule=schedule, routed_quant=routed_q, shared_quant=shared_q)
    if rows in MOE_PREFILL_ROWS:
        return PrefillMoEOp(rows, schedule="grouped", routed_quant=routed_q, shared_quant=shared_q)
    raise ValueError(f"Unsupported Qwen4 MoE kernel rows: {rows}")


def gdn_decode_op() -> KernelOp:
    from tiiny_kernels.ops.recurrent import GatedDeltaDecodeOp

    return GatedDeltaDecodeOp(paired_qk=True)


def causal_attention_op(rows: int) -> KernelOp:
    from tiiny_kernels.ops.attention.causal import CausalDecodeOp, CausalPrefillOp

    if rows == 1:
        return CausalDecodeOp()
    if rows == 256:
        return CausalPrefillOp()
    raise ValueError(f"Unsupported Qwen4 causal attention rows: {rows}")


def qsa_pool_op(rows: int) -> KernelOp:
    from tiiny_kernels.ops.attention.qsa.history import IndexPoolOp

    return IndexPoolOp(rows)


def qsa_block_op() -> KernelOp:
    from tiiny_kernels.ops.attention import QsaBlockOp

    return QsaBlockOp(1)


def qsa_append_op() -> KernelOp:
    from tiiny_kernels.ops.attention.qsa.history import IndexAppendOp

    return IndexAppendOp(256)


def qsa_select_op() -> KernelOp:
    from tiiny_kernels.ops.attention import QsaSelectOp

    return QsaSelectOp(256)


def qsa_prefill_op() -> KernelOp:
    from tiiny_kernels.ops.attention import QsaPrefillOp

    return QsaPrefillOp()


@dataclass(frozen=True)
class Qwen4MoeKernelStages:
    """Resolved external tiiny-kernels stages and specs for one Qwen4-MoE sequence bucket."""

    moe_stage: Any | None = None
    moe_spec: KernelSpecV2 | None = None
    moe_weight_layouts: tuple[WeightLayout, ...] = ()
    gdn_decode_stage: Any | None = None
    causal_attn_stage: Any | None = None
    causal_attn_spec: KernelSpec | None = None
    qsa_pool_stage: Any | None = None
    qsa_pool_spec: KernelSpec | None = None
    qsa_block_stage: Any | None = None
    qsa_block_spec: KernelSpec | None = None
    qsa_append_stage: Any | None = None
    qsa_select_stage: Any | None = None
    qsa_prefill_stage: Any | None = None
    qsa_prefill_spec: KernelSpec | None = None

    @property
    def uses_moe(self) -> bool:
        return self.moe_stage is not None

    @property
    def uses_gdn_decode(self) -> bool:
        return self.gdn_decode_stage is not None

    @property
    def uses_qsa(self) -> bool:
        return self.qsa_pool_stage is not None and (
            self.qsa_block_stage is not None or self.qsa_prefill_stage is not None
        )

    @property
    def uses_causal_attention(self) -> bool:
        return self.causal_attn_stage is not None and not self.uses_qsa

    @property
    def any_active(self) -> bool:
        return self.uses_moe or self.uses_gdn_decode or self.uses_qsa or self.uses_causal_attention


class _Qwen4MoeExpertMLP(nn.Module):
    """Typed MLP container holding the W4 routed experts and W8 shared expert."""

    def __init__(self, config: Qwen4MoeCraftConfig, *, moe_bits: int, shared_bits: int) -> None:
        self.num_experts = config.num_experts
        self.experts = nn.MoE(
            config.hidden_size,
            config.moe_intermediate_size,
            config.num_experts,
            config.num_experts_per_tok,
            bits=moe_bits,
            normalize_routing_weights=True,
        )
        experts, width, hidden = config.num_experts, config.moe_intermediate_size, config.hidden_size
        self.experts.set_checkpoint_bindings(
            {
                "gate.weight": CheckpointBinding(
                    "gate_up_proj",
                    transforms=(
                        TensorTransform("reshape", (experts, 2, width, hidden)),
                        TensorTransform.select(axis=1, start=0, step=2),
                        TensorTransform("reshape", (experts, width, hidden)),
                    ),
                ),
                "up.weight": CheckpointBinding(
                    "gate_up_proj",
                    transforms=(
                        TensorTransform("reshape", (experts, 2, width, hidden)),
                        TensorTransform.select(axis=1, start=1, step=2),
                        TensorTransform("reshape", (experts, width, hidden)),
                    ),
                ),
                "down.weight": CheckpointBinding("down_proj"),
            }
        )
        self.shared_expert = Qwen4MoeSharedExpert(config, bits=shared_bits)

    def forward(self, x: Tensor, logits: Tensor) -> Tensor:
        scores = Slice(2, 0, self.num_experts)(logits)
        return add(self.experts(x, softmax(scores, dim=-1)), self.shared_expert(x))


class Qwen4MoeExpertWeightSpec(nn.Model):
    """Register Qwen4 W4 routed + W8 shared expert SSFP groups for PackedWeight packing."""

    def __init__(self, config: Qwen4MoeCraftConfig, *, moe_bits: int, shared_bits: int) -> None:
        self.mlp = _Qwen4MoeExpertMLP(config, moe_bits=moe_bits, shared_bits=shared_bits)

    def forward(self, x: Tensor, logits: Tensor) -> Tensor:
        return self.mlp.forward(x, logits)


def declare_moe_packed_weights(
    registry: BindingRegistry,
    layer_indices: Sequence[int],
    layouts: Sequence[WeightLayout],
    *,
    checkpoint_prefix: str,
) -> dict[tuple[int, str], PackedWeight]:
    """Attach one PackedWeight per (layer, role) to the registered SSFP expert groups."""
    groups = {item.source.name: item for item in registry.catalog() if isinstance(item, QuantizationWeight)}
    tables: dict[tuple[int, str], PackedWeight] = {}
    for layer in layer_indices:
        for layout in layouts:
            role = layout.role
            shared, _, proj = role.rpartition("_")
            path = f"shared_expert.{proj}_proj" if shared else f"experts.{proj}"
            name = f"{checkpoint_prefix}.layers.{layer}.mlp.{path}.weight"
            tables[layer, role] = PackedWeight(groups[name], layout, layer, role)
    return tables


def _combine_residual(
    hyper: Tensor, branch_out: Tensor, injection: Tensor, *, sequence_length: int, hc_count: int, hidden_size: int
) -> Tensor:
    inj = mul(
        reshape(branch_out, (1, sequence_length, 1, hidden_size)),
        reshape(injection, (1, sequence_length, hc_count, 1)),
    )
    return add(hyper, reshape(inj, (1, sequence_length, hc_count * hidden_size)))


def _apply_partial_rope(value: Tensor, cos: Tensor, sin: Tensor, *, rotary_dim: int, width: int) -> Tensor:
    rotated = RoPE()(Slice(3, 0, rotary_dim)(value), cos, sin)
    return concat((rotated, Slice(3, rotary_dim, width)(value)), 3)


class Qwen4MoePLEStage(nn.Model):
    def __init__(self, config: Qwen4MoeCraftConfig, *, sequence_length: int, bits: int) -> None:
        self.ple = Qwen4MoePLEBlock(config, sequence_length=sequence_length, bits=bits)

    def forward(
        self,
        hyper: Tensor,
        ple_embedding: Tensor,
        ple_conv_in: Tensor,
        linear_mask: Tensor,
        current: Tensor,
    ) -> tuple[Tensor, Tensor]:
        return self.ple.forward(hyper, ple_embedding, ple_conv_in, linear_mask, current)


class Qwen4MoeResidualInject(nn.Model):
    def __init__(self, config: Qwen4MoeCraftConfig, *, sequence_length: int) -> None:
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.sequence_length = sequence_length

    def forward(self, residual: Tensor, branch_out: Tensor, injection: Tensor) -> Tensor:
        return _combine_residual(
            residual,
            branch_out,
            injection,
            sequence_length=self.sequence_length,
            hc_count=self.hc_count,
            hidden_size=self.hidden_size,
        )


class Qwen4MoePostAttnRoute(nn.Model):
    """Combine attention residual, run MLP hyper-connection, and project [1, s, 384] router logits."""

    def __init__(self, config: Qwen4MoeCraftConfig, *, sequence_length: int, bits: int) -> None:
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.sequence_length = sequence_length
        self.mlp_hyper_connection = Qwen4MoeGatedResidual(
            config, sequence_length=sequence_length, bits=bits, use_combine=True
        )
        self.router = nn.Linear(config.hidden_size, 384, bias=False, precision=HMFP(16, 16))
        self.set_checkpoint_bindings(
            {
                "router.weight": CheckpointBinding(
                    ("mlp.gate.weight", "mlp.shared_expert_gate.weight"),
                    transforms=(TensorTransform("concat", (0,)), TensorTransform.pad(axis=0, after=127)),
                )
            }
        )

    def forward(
        self, hyper: Tensor, attn_out: Tensor, attn_inj: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        residual = _combine_residual(
            hyper,
            attn_out,
            attn_inj,
            sequence_length=self.sequence_length,
            hc_count=self.hc_count,
            hidden_size=self.hidden_size,
        )
        mlp_x, mlp_inj = self.mlp_hyper_connection.forward(residual)
        return residual, mlp_inj, mlp_x, self.router.forward(mlp_x)


class Qwen4MoePostAttnNativeMLP(nn.Model):
    """Combine attention residual and run native HMCC MoE + MLP hyper-connection."""

    def __init__(
        self, config: Qwen4MoeCraftConfig, *, sequence_length: int, bits: int, ffn_bits: int, moe_bits: int
    ) -> None:
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.sequence_length = sequence_length
        self.mlp_hyper_connection = Qwen4MoeGatedResidual(
            config, sequence_length=sequence_length, bits=bits, use_combine=True
        )
        self.mlp = Qwen4MoeSparseMLP(config, bits=moe_bits, shared_bits=ffn_bits)

    def forward(self, hyper: Tensor, attn_out: Tensor, attn_inj: Tensor) -> Tensor:
        residual = _combine_residual(
            hyper,
            attn_out,
            attn_inj,
            sequence_length=self.sequence_length,
            hc_count=self.hc_count,
            hidden_size=self.hidden_size,
        )
        mixed, mlp_inj = self.mlp_hyper_connection.forward(residual)
        mlp_out = self.mlp.forward(mixed)
        return self.mlp_hyper_connection.combine(residual, mlp_out, mlp_inj)


class _GDNDecodePreModule(nn.Module):
    """GDN decode prefix producing paired 16-head Q/K, 32-head V, gate, beta, z, and next conv state."""

    def __init__(self, config: Qwen4MoeCraftConfig, *, bits: int) -> None:
        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.k_dim = config.linear_key_head_dim
        self.v_dim = config.linear_value_head_dim
        self.conv_dim = 2 * self.num_k_heads * self.k_dim + self.num_v_heads * self.v_dim
        hidden = config.hidden_size
        self.in_proj_qkv = nn.SSFPLinear(hidden, self.conv_dim, bits=bits, bias=False)
        self.in_proj_z = nn.SSFPLinear(hidden, self.num_v_heads * self.v_dim, bits=bits, bias=False)
        self.in_proj_b = nn.SSFPLinear(hidden, self.num_v_heads, bits=bits, bias=False)
        self.in_proj_a = nn.SSFPLinear(hidden, self.num_v_heads, bits=bits, bias=False)
        self.conv1d = Qwen4MoeDepthwiseConvTail(self.conv_dim, 1)
        self.conv_cache_slice = DynamicSlice(valid_length=4, axes=2)
        self.A_log = nn.Parameter((self.num_v_heads,))
        self.dt_bias = nn.Parameter((self.num_v_heads,))
        self.norm_l2 = Normalization(p=2, dim=-1, eps=5e-5)

    def forward(
        self,
        hidden: Tensor,
        conv_in: Tensor,
        linear_mask: Tensor,
        current: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        nk, nv, dk, dv = self.num_k_heads, self.num_v_heads, self.k_dim, self.v_dim
        mask = reshape(linear_mask, (1, 1, 1))
        hidden = mul(hidden, mask)
        qkv = self.in_proj_qkv.forward(hidden)
        z = reshape(self.in_proj_z.forward(hidden), (1, 1, nv, dv))
        b = self.in_proj_b.forward(hidden)
        a = self.in_proj_a.forward(hidden)
        mixed = transpose(qkv, (0, 2, 1))
        cache_input = concat((conv_in, mixed), 2)
        conv = mul(_activation(self.conv1d.forward(cache_input), "silu"), reshape(linear_mask, (1, 1, 1)))
        conv_out = self.conv_cache_slice(cache_input, current)
        mixed = transpose(conv, (0, 2, 1))
        key_width = nk * dk
        query = reshape(Slice(2, 0, key_width)(mixed), (1, 1, nk, dk))
        key = reshape(Slice(2, key_width, 2 * key_width)(mixed), (1, 1, nk, dk))
        value = reshape(Slice(2, 2 * key_width, self.conv_dim)(mixed), (1, 1, nv, dv))
        mask_qkv = reshape(linear_mask, (1, 1, 1, 1))
        value = mul(value, mask_qkv)
        query = mul(
            mul(self.norm_l2(query), mask_qkv),
            tir.constant("model.gdn.chunk_scale", tir.TensorSpec((1,))),
        )
        key = mul(self.norm_l2(key), mask_qkv)
        beta = mul(_activation(b, "sigmoid"), mask)
        gate = mul(
            mul(exp(reshape(self.A_log.value(), (1, 1, nv))), _activation(add(a, self.dt_bias.value()), "softplus")),
            tir.constant("model.gdn.minus_one", tir.TensorSpec((1,))),
        )
        gate = mul(gate, mask)
        return (
            transpose(query, (0, 2, 1, 3)),
            transpose(key, (0, 2, 1, 3)),
            transpose(value, (0, 2, 1, 3)),
            transpose(gate, (0, 2, 1)),
            transpose(beta, (0, 2, 1)),
            z,
            conv_out,
        )


class _GDNDecodePostModule(nn.Module):
    def __init__(self, config: Qwen4MoeCraftConfig, *, bits: int) -> None:
        self.num_v_heads = config.linear_num_value_heads
        self.v_dim = config.linear_value_head_dim
        self.output_gate_type = config.output_gate_type
        self.norm = nn.RMSNorm(self.v_dim, eps=config.rms_norm_eps)
        self.out_proj = nn.SSFPLinear(self.num_v_heads * self.v_dim, config.hidden_size, bits=bits, bias=False)

    def forward(self, core: Tensor, z: Tensor, linear_mask: Tensor) -> Tensor:
        nv, dv = self.num_v_heads, self.v_dim
        core = transpose(core, (0, 2, 1, 3))
        core = mul(self.norm.forward(core), _activation(z, self.output_gate_type))
        core = reshape(core, (1, 1, nv * dv))
        return mul(self.out_proj.forward(core), reshape(linear_mask, (1, 1, 1)))


class Qwen4MoeAttnHCGDNPre(nn.Model):
    """Fused attn hyper-connection + GDN decode prefix (eliminates intermediate GM round-trip)."""

    def __init__(self, config: Qwen4MoeCraftConfig, *, bits: int) -> None:
        self.attn_hyper_connection = Qwen4MoeGatedResidual(config, sequence_length=1, bits=bits, use_combine=True)
        self.linear_attn = _GDNDecodePreModule(config, bits=bits)

    def forward(
        self,
        hyper: Tensor,
        conv_in: Tensor,
        linear_mask: Tensor,
        current: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        mixed, attn_inj = self.attn_hyper_connection.forward(hyper)
        q, k, v, gate, beta, z, conv_out = self.linear_attn.forward(mixed, conv_in, linear_mask, current)
        return attn_inj, q, k, v, gate, beta, z, conv_out


class Qwen4MoeGDNPostRoute(nn.Model):
    """Fused GDN decode post-projection + residual combine + MLP hyper-connection + MoE router."""

    def __init__(self, config: Qwen4MoeCraftConfig, *, bits: int) -> None:
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.linear_attn = _GDNDecodePostModule(config, bits=bits)
        self.mlp_hyper_connection = Qwen4MoeGatedResidual(config, sequence_length=1, bits=bits, use_combine=True)
        self.router = nn.Linear(config.hidden_size, 384, bias=False, precision=HMFP(16, 16))
        self.set_checkpoint_bindings(
            {
                "router.weight": CheckpointBinding(
                    ("mlp.gate.weight", "mlp.shared_expert_gate.weight"),
                    transforms=(TensorTransform("concat", (0,)), TensorTransform.pad(axis=0, after=127)),
                )
            }
        )

    def forward(
        self,
        hyper: Tensor,
        core: Tensor,
        z: Tensor,
        linear_mask: Tensor,
        attn_inj: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        attn_out = self.linear_attn.forward(core, z, linear_mask)
        residual = _combine_residual(
            hyper, attn_out, attn_inj, sequence_length=1, hc_count=self.hc_count, hidden_size=self.hidden_size
        )
        mlp_x, mlp_inj = self.mlp_hyper_connection.forward(residual)
        return residual, mlp_inj, mlp_x, self.router.forward(mlp_x)


class Qwen4MoeGDNPostNativeMLP(nn.Model):
    """Fused GDN decode post-projection + residual combine + native HMCC MoE."""

    def __init__(self, config: Qwen4MoeCraftConfig, *, bits: int, ffn_bits: int, moe_bits: int) -> None:
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.linear_attn = _GDNDecodePostModule(config, bits=bits)
        self.mlp_hyper_connection = Qwen4MoeGatedResidual(config, sequence_length=1, bits=bits, use_combine=True)
        self.mlp = Qwen4MoeSparseMLP(config, bits=moe_bits, shared_bits=ffn_bits)

    def forward(
        self, hyper: Tensor, core: Tensor, z: Tensor, linear_mask: Tensor, attn_inj: Tensor
    ) -> Tensor:
        attn_out = self.linear_attn.forward(core, z, linear_mask)
        residual = _combine_residual(
            hyper, attn_out, attn_inj, sequence_length=1, hc_count=self.hc_count, hidden_size=self.hidden_size
        )
        mixed, mlp_inj = self.mlp_hyper_connection.forward(residual)
        mlp_out = self.mlp.forward(mixed)
        return self.mlp_hyper_connection.combine(residual, mlp_out, mlp_inj)


class Qwen4MoeAttnHCLinearNative(nn.Model):
    """Fused attn hyper-connection + native GDN linear attention stage."""

    def __init__(self, config: Qwen4MoeCraftConfig, *, sequence_length: int, bits: int) -> None:
        self.attn_hyper_connection = Qwen4MoeGatedResidual(
            config, sequence_length=sequence_length, bits=bits, use_combine=True
        )
        self.linear_attn = Qwen4MoeLinearAttention(config, sequence_length=sequence_length, bits=bits)

    def forward(
        self,
        hyper: Tensor,
        linear_mask: Tensor,
        current: Tensor,
        ports: GDNCachePorts[Tensor],
    ) -> tuple[Tensor, Tensor, Tensor] | tuple[Tensor, Tensor, Tensor, Tensor]:
        mixed, attn_inj = self.attn_hyper_connection.forward(hyper)
        out = self.linear_attn.forward(mixed, ports, linear_mask, current)
        return (attn_inj, *out)


class _CausalAttnProjModule(nn.Module):
    def __init__(self, config: Qwen4MoeCraftConfig, *, sequence_length: int, bits: int) -> None:
        self.sequence_length = sequence_length
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.rotary_dim = config.rotary_dim
        hidden = config.hidden_size
        self.q_proj = nn.SSFPLinear(hidden, self.num_heads * self.head_dim * 2, bits=bits, bias=False)
        self.k_proj = nn.SSFPLinear(hidden, self.num_kv_heads * self.head_dim, bits=bits, bias=False)
        self.v_proj = nn.SSFPLinear(hidden, self.num_kv_heads * self.head_dim, bits=bits, bias=False)
        self.q_norm = Qwen4MoeRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen4MoeRMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(self, hidden: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        s = self.sequence_length
        h, kv, hd, rd = self.num_heads, self.num_kv_heads, self.head_dim, self.rotary_dim
        cos_b = reshape(cos, (1, s, 1, rd))
        sin_b = reshape(sin, (1, s, 1, rd))
        qg = reshape(self.q_proj.forward(hidden), (1, s, h, 2 * hd))
        query = self.q_norm.forward(Slice(3, 0, hd)(qg))
        gate = reshape(Slice(3, hd, 2 * hd)(qg), (1, s, h * hd))
        key = self.k_norm.forward(reshape(self.k_proj.forward(hidden), (1, s, kv, hd)))
        value = reshape(self.v_proj.forward(hidden), (1, s, kv, hd))
        query = mul(
            _apply_partial_rope(query, cos_b, sin_b, rotary_dim=rd, width=hd),
            tir.constant("model.attn.q_scale", tir.TensorSpec((1,))),
        )
        key = _apply_partial_rope(key, cos_b, sin_b, rotary_dim=rd, width=hd)
        return transpose(query, (0, 2, 1, 3)), transpose(key, (0, 2, 1, 3)), transpose(value, (0, 2, 1, 3)), gate


class _QsaProjModule(nn.Module):
    def __init__(self, config: Qwen4MoeCraftConfig, *, sequence_length: int, bits: int) -> None:
        self.sequence_length = sequence_length
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.rotary_dim = config.rotary_dim
        hidden = config.hidden_size
        self.q_proj = nn.SSFPLinear(hidden, self.num_heads * self.head_dim * 2, bits=bits, bias=False)
        self.k_proj = nn.SSFPLinear(hidden, self.num_kv_heads * self.head_dim, bits=bits, bias=False)
        self.v_proj = nn.SSFPLinear(hidden, self.num_kv_heads * self.head_dim, bits=bits, bias=False)
        self.q_norm = Qwen4MoeRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen4MoeRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.index_qk_proj = nn.SSFPLinear(hidden, 640, bits=bits, bias=False)
        self.index_q_norm = Qwen4MoeRMSNorm(128, eps=config.rms_norm_eps)
        self.set_checkpoint_bindings(
            {
                "index_qk_proj.weight": CheckpointBinding("indexer.index_qk_proj.weight"),
                "index_q_norm.weight": CheckpointBinding(
                    "indexer.q_layernorm.weight", transforms=(TensorTransform.add(1),)
                ),
            }
        )

    def forward(
        self, hidden: Tensor, cos: Tensor, sin: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        s = self.sequence_length
        h, kv, hd, rd = self.num_heads, self.num_kv_heads, self.head_dim, self.rotary_dim
        cos_2d = reshape(cos, (1, s, rd))
        sin_2d = reshape(sin, (1, s, rd))
        cos_b = reshape(cos_2d, (1, s, 1, rd))
        sin_b = reshape(sin_2d, (1, s, 1, rd))
        qg = reshape(self.q_proj.forward(hidden), (1, s, h, 2 * hd))
        query = self.q_norm.forward(Slice(3, 0, hd)(qg))
        gate = reshape(Slice(3, hd, 2 * hd)(qg), (1, s, h * hd))
        key = self.k_norm.forward(reshape(self.k_proj.forward(hidden), (1, s, kv, hd)))
        value = reshape(self.v_proj.forward(hidden), (1, s, kv, hd))
        query = mul(
            _apply_partial_rope(query, cos_b, sin_b, rotary_dim=rd, width=hd),
            tir.constant("model.attn.q_scale", tir.TensorSpec((1,))),
        )
        key = _apply_partial_rope(key, cos_b, sin_b, rotary_dim=rd, width=hd)
        index = self.index_qk_proj.forward(hidden)
        iq = self.index_q_norm.forward(reshape(Slice(2, 0, 512)(index), (1, s, 4, 128)))
        iq = _apply_partial_rope(iq, cos_b, sin_b, rotary_dim=rd, width=128)
        raw_key = concat((Slice(2, 512, 640)(index), cos_2d, sin_2d), 2)
        return (
            transpose(query, (0, 2, 1, 3)),
            transpose(key, (0, 2, 1, 3)),
            transpose(value, (0, 2, 1, 3)),
            gate,
            iq,
            raw_key,
        )


class _AttnOutModule(nn.Module):
    def __init__(self, config: Qwen4MoeCraftConfig, *, sequence_length: int, bits: int) -> None:
        self.sequence_length = sequence_length
        self.inner = config.num_attention_heads * config.head_dim
        self.o_proj = nn.SSFPLinear(self.inner, config.hidden_size, bits=bits, bias=False)

    def forward(self, context: Tensor, gate: Tensor) -> Tensor:
        flat = reshape(transpose(context, (0, 2, 1, 3)), (1, self.sequence_length, self.inner))
        return self.o_proj.forward(mul(flat, _activation(gate, "sigmoid")))


class Qwen4MoeAttnHCQsaProj(nn.Model):
    """Fused attn hyper-connection + QSA Q/K/V/indexer projection stage."""

    def __init__(self, config: Qwen4MoeCraftConfig, *, sequence_length: int, bits: int) -> None:
        self.attn_hyper_connection = Qwen4MoeGatedResidual(
            config, sequence_length=sequence_length, bits=bits, use_combine=True
        )
        self.self_attn = _QsaProjModule(config, sequence_length=sequence_length, bits=bits)

    def forward(
        self, hyper: Tensor, cos: Tensor, sin: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        mixed, attn_inj = self.attn_hyper_connection.forward(hyper)
        q, k, v, gate, iq, raw_k = self.self_attn.forward(mixed, cos, sin)
        return attn_inj, q, k, v, gate, iq, raw_k


class Qwen4MoeAttnHCCausalProj(nn.Model):
    """Fused attn hyper-connection + Causal Attention Q/K/V projection stage."""

    def __init__(self, config: Qwen4MoeCraftConfig, *, sequence_length: int, bits: int) -> None:
        self.attn_hyper_connection = Qwen4MoeGatedResidual(
            config, sequence_length=sequence_length, bits=bits, use_combine=True
        )
        self.self_attn = _CausalAttnProjModule(config, sequence_length=sequence_length, bits=bits)

    def forward(self, hyper: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        mixed, attn_inj = self.attn_hyper_connection.forward(hyper)
        q, k, v, gate = self.self_attn.forward(mixed, cos, sin)
        return attn_inj, q, k, v, gate


class Qwen4MoeAttnHCNativeAttn(nn.Model):
    """Fused attn hyper-connection + native FlashAttention stage."""

    def __init__(
        self,
        config: Qwen4MoeCraftConfig,
        *,
        sequence_length: int,
        context_length: int,
        bits: int,
        qkvp_bits: int,
    ) -> None:
        self.attn_hyper_connection = Qwen4MoeGatedResidual(
            config, sequence_length=sequence_length, bits=bits, use_combine=True
        )
        self.self_attn = Qwen4MoeAttention(
            config,
            sequence_length=sequence_length,
            context_length=context_length,
            bits=bits,
            qkvp_bits=qkvp_bits,
        )

    def forward(
        self,
        hyper: Tensor,
        valid: Tensor,
        current: Tensor,
        cos: Tensor,
        sin: Tensor,
        ports: CachePorts[Tensor],
    ) -> tuple[Tensor, Tensor]:
        mixed, attn_inj = self.attn_hyper_connection.forward(hyper)
        attn_out = self.self_attn.forward(mixed, ports, valid, current, cos, sin)
        return attn_inj, attn_out


class Qwen4MoeQsaGroupKeys(nn.Model):
    """Apply indexer k_layernorm and partial RoPE to pooled 4-token index keys."""

    def __init__(self, config: Qwen4MoeCraftConfig) -> None:
        self.rotary_dim = config.rotary_dim
        self.index_k_norm = Qwen4MoeRMSNorm(128, eps=config.rms_norm_eps)
        self.set_checkpoint_bindings(
            {
                "index_k_norm.weight": CheckpointBinding(
                    "self_attn.indexer.k_layernorm.weight", transforms=(TensorTransform.add(1),)
                )
            }
        )

    def forward(self, pooled: Tensor) -> Tensor:
        rd = self.rotary_dim
        key = self.index_k_norm.forward(Slice(2, 0, 128)(pooled))
        cos = Slice(2, 128, 128 + rd)(pooled)
        sin = Slice(2, 128 + rd, 128 + 2 * rd)(pooled)
        rotated = RoPE()(Slice(2, 0, rd)(key), cos, sin)
        return concat((rotated, Slice(2, rd, 128)(key)), 2)


class Qwen4MoeAttnOutRoute(nn.Model):
    """Fused attention output gate + o_proj + residual combine + MLP hyper-connection + MoE router."""

    def __init__(self, config: Qwen4MoeCraftConfig, *, sequence_length: int, bits: int) -> None:
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.sequence_length = sequence_length
        self.self_attn = _AttnOutModule(config, sequence_length=sequence_length, bits=bits)
        self.mlp_hyper_connection = Qwen4MoeGatedResidual(
            config, sequence_length=sequence_length, bits=bits, use_combine=True
        )
        self.router = nn.Linear(config.hidden_size, 384, bias=False, precision=HMFP(16, 16))
        self.set_checkpoint_bindings(
            {
                "router.weight": CheckpointBinding(
                    ("mlp.gate.weight", "mlp.shared_expert_gate.weight"),
                    transforms=(TensorTransform("concat", (0,)), TensorTransform.pad(axis=0, after=127)),
                )
            }
        )

    def forward(
        self, hyper: Tensor, context: Tensor, gate: Tensor, attn_inj: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        attn_out = self.self_attn.forward(context, gate)
        residual = _combine_residual(
            hyper,
            attn_out,
            attn_inj,
            sequence_length=self.sequence_length,
            hc_count=self.hc_count,
            hidden_size=self.hidden_size,
        )
        mlp_x, mlp_inj = self.mlp_hyper_connection.forward(residual)
        return residual, mlp_inj, mlp_x, self.router.forward(mlp_x)


class Qwen4MoeAttnOutNativeMLP(nn.Model):
    """Fused attention output gate + o_proj + residual combine + native HMCC MoE."""

    def __init__(
        self, config: Qwen4MoeCraftConfig, *, sequence_length: int, bits: int, ffn_bits: int, moe_bits: int
    ) -> None:
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.sequence_length = sequence_length
        self.self_attn = _AttnOutModule(config, sequence_length=sequence_length, bits=bits)
        self.mlp_hyper_connection = Qwen4MoeGatedResidual(
            config, sequence_length=sequence_length, bits=bits, use_combine=True
        )
        self.mlp = Qwen4MoeSparseMLP(config, bits=moe_bits, shared_bits=ffn_bits)

    def forward(self, hyper: Tensor, context: Tensor, gate: Tensor, attn_inj: Tensor) -> Tensor:
        attn_out = self.self_attn.forward(context, gate)
        residual = _combine_residual(
            hyper,
            attn_out,
            attn_inj,
            sequence_length=self.sequence_length,
            hc_count=self.hc_count,
            hidden_size=self.hidden_size,
        )
        mixed, mlp_inj = self.mlp_hyper_connection.forward(residual)
        mlp_out = self.mlp.forward(mixed)
        return self.mlp_hyper_connection.combine(residual, mlp_out, mlp_inj)


def build_qwen4_kernel_program(graph: Qwen4MoeGraph, bindings: nn.ModelBindings) -> Qwen4MoeBuild:
    """Assemble the optimized cpp-v2 + tiiny-kernels graph for a Qwen4MoeGraph bucket."""
    from tiiny_export.exporters.llm.qwen4_moe.craft.graph import Qwen4MoeBuild
    from tiiny_export.exporters.llm.qwen4_moe.craft.weights import register_constants
    from tiiny_kernels.xh2.craft import bind_graph, validate_writes

    ks = graph.kernel_stages
    assert ks is not None
    config = graph.config
    s = graph.sequence_length
    ple_idx = config.ple_layer_idx
    layer_prefix = f"{config.checkpoint_prefix}.layers"

    def v2(stage: tir.Stage, name: str) -> tir.Stage:
        return replace(stage, name=name, codegen_backend="cpp-v2")

    if ks.uses_moe:
        bindings.bind_component(
            Qwen4MoeExpertWeightSpec(
                config,
                moe_bits=graph.precision.moe_weights,
                shared_bits=graph.precision.ffn_weights,
            ),
            prefix=layer_prefix,
            indices=tuple(range(config.num_hidden_layers)),
        )

    expand_stage = v2(tir.stage(Qwen4MoeStreamExpand(config.hc_count).as_block()), "q4_expand")
    rope_stage = v2(
        tir.stage(
            Qwen4MoeRope(
                context_length=graph.context_length,
                rotary_dim=config.rotary_dim,
                sequence_length=s,
            ).as_block()
        ),
        "q4_rope",
    )
    inject_stage = v2(tir.stage(Qwen4MoeResidualInject(config, sequence_length=s).as_block()), "q4_inject")

    layer_stages: list[dict[str, tir.Stage]] = []
    for index, kind in enumerate(config.layer_types):
        entry: dict[str, tir.Stage] = {}
        if kind == "linear_attention" and index == ple_idx:
            entry["ple"] = v2(
                bindings.bind_model(
                    Qwen4MoePLEStage(config, sequence_length=s, bits=graph.precision.attention_weights),
                    prefix=layer_prefix,
                    indices=(index,),
                ),
                f"q4_l{index}_ple",
            )
        if kind == "linear_attention":
            if s == 1 and ks.uses_gdn_decode:
                entry["gdn_pre"] = v2(
                    bindings.bind_model(
                        Qwen4MoeAttnHCGDNPre(config, bits=graph.precision.attention_weights),
                        prefix=layer_prefix,
                        indices=(index,),
                    ),
                    f"q4_l{index}_gdn_pre",
                )
                if ks.uses_moe:
                    entry["gdn_post_route"] = v2(
                        bindings.bind_model(
                            Qwen4MoeGDNPostRoute(config, bits=graph.precision.attention_weights),
                            prefix=layer_prefix,
                            indices=(index,),
                        ),
                        f"q4_l{index}_gdn_post_route",
                    )
                else:
                    entry["gdn_post_mlp"] = v2(
                        bindings.bind_model(
                            Qwen4MoeGDNPostNativeMLP(
                                config,
                                bits=graph.precision.attention_weights,
                                ffn_bits=graph.precision.ffn_weights,
                                moe_bits=graph.precision.moe_weights,
                            ),
                            prefix=layer_prefix,
                            indices=(index,),
                        ),
                        f"q4_l{index}_gdn_post_mlp",
                    )
            else:
                entry["linear_native"] = v2(
                    bindings.bind_model(
                        Qwen4MoeAttnHCLinearNative(config, sequence_length=s, bits=graph.precision.attention_weights),
                        prefix=layer_prefix,
                        indices=(index,),
                        layer_ports=graph.linear_cache_specs(),
                    ),
                    f"q4_l{index}_gdn_native",
                )
                if ks.uses_moe:
                    entry["post_attn_route"] = v2(
                        bindings.bind_model(
                            Qwen4MoePostAttnRoute(config, sequence_length=s, bits=graph.precision.attention_weights),
                            prefix=layer_prefix,
                            indices=(index,),
                        ),
                        f"q4_l{index}_route",
                    )
                else:
                    entry["post_attn_mlp"] = v2(
                        bindings.bind_model(
                            Qwen4MoePostAttnNativeMLP(
                                config,
                                sequence_length=s,
                                bits=graph.precision.attention_weights,
                                ffn_bits=graph.precision.ffn_weights,
                                moe_bits=graph.precision.moe_weights,
                            ),
                            prefix=layer_prefix,
                            indices=(index,),
                        ),
                        f"q4_l{index}_mlp_native",
                    )
        else:
            if ks.uses_qsa:
                entry["qsa_proj"] = v2(
                    bindings.bind_model(
                        Qwen4MoeAttnHCQsaProj(config, sequence_length=s, bits=graph.precision.attention_weights),
                        prefix=layer_prefix,
                        indices=(index,),
                    ),
                    f"q4_l{index}_qsa_proj",
                )
                entry["qsa_keys"] = v2(
                    bindings.bind_model(
                        Qwen4MoeQsaGroupKeys(config),
                        prefix=layer_prefix,
                        indices=(index,),
                    ),
                    f"q4_l{index}_qsa_keys",
                )
            elif ks.uses_causal_attention:
                entry["causal_proj"] = v2(
                    bindings.bind_model(
                        Qwen4MoeAttnHCCausalProj(config, sequence_length=s, bits=graph.precision.attention_weights),
                        prefix=layer_prefix,
                        indices=(index,),
                    ),
                    f"q4_l{index}_causal_proj",
                )
            else:
                entry["attn_native"] = v2(
                    bindings.bind_model(
                        Qwen4MoeAttnHCNativeAttn(
                            config,
                            sequence_length=s,
                            context_length=graph.context_length,
                            bits=graph.precision.attention_weights,
                            qkvp_bits=graph.precision.attention_qkvp,
                        ),
                        prefix=layer_prefix,
                        indices=(index,),
                        layer_ports=graph.full_ports(),
                    ),
                    f"q4_l{index}_attn_native",
                )

            if ks.uses_qsa or ks.uses_causal_attention:
                if ks.uses_moe:
                    entry["attn_out_route"] = v2(
                        bindings.bind_model(
                            Qwen4MoeAttnOutRoute(config, sequence_length=s, bits=graph.precision.attention_weights),
                            prefix=layer_prefix,
                            indices=(index,),
                        ),
                        f"q4_l{index}_attn_out_route",
                    )
                else:
                    entry["attn_out_mlp"] = v2(
                        bindings.bind_model(
                            Qwen4MoeAttnOutNativeMLP(
                                config,
                                sequence_length=s,
                                bits=graph.precision.attention_weights,
                                ffn_bits=graph.precision.ffn_weights,
                                moe_bits=graph.precision.moe_weights,
                            ),
                            prefix=layer_prefix,
                            indices=(index,),
                        ),
                        f"q4_l{index}_attn_out_mlp",
                    )
            elif ks.uses_moe:
                entry["post_attn_route"] = v2(
                    bindings.bind_model(
                        Qwen4MoePostAttnRoute(config, sequence_length=s, bits=graph.precision.attention_weights),
                        prefix=layer_prefix,
                        indices=(index,),
                    ),
                    f"q4_l{index}_route",
                )
            else:
                entry["post_attn_mlp"] = v2(
                    bindings.bind_model(
                        Qwen4MoePostAttnNativeMLP(
                            config,
                            sequence_length=s,
                            bits=graph.precision.attention_weights,
                            ffn_bits=graph.precision.ffn_weights,
                            moe_bits=graph.precision.moe_weights,
                        ),
                        prefix=layer_prefix,
                        indices=(index,),
                    ),
                    f"q4_l{index}_mlp_native",
                )
        layer_stages.append(entry)

    head = (Qwen4MoeShortlistHead if graph.shortlist else Qwen4MoeHead)(
        config,
        bits=graph.precision.head_weights,
        hc_bits=graph.precision.attention_weights,
    )
    head_stage = v2(bindings.bind_model(head, prefix=config.checkpoint_prefix), "q4_head")

    register_constants(graph, bindings.registry)
    registry = bindings.finish()

    packed_tables = (
        declare_moe_packed_weights(
            registry,
            range(config.num_hidden_layers),
            ks.moe_weight_layouts,
            checkpoint_prefix=config.checkpoint_prefix,
        )
        if ks.uses_moe
        else {}
    )

    graph_inputs: dict[str, tir.TensorSpec] = {
        "hidden": graph.hidden_spec(),
        "time_position_ids": graph.position_spec(),
        "height_position_ids": graph.position_spec(),
        "width_position_ids": graph.position_spec(),
        "valid": graph.length_spec(),
        "current": graph.length_spec(),
        "linear_mask": graph.mask_spec(),
    }
    if ple_idx is not None:
        graph_inputs["ple_embedding"] = graph.ple_embedding_spec()
        graph_inputs["ple_conv_in"] = graph.ple_conv_spec()
    if s == 1 and ks.uses_gdn_decode:
        linear_specs = graph.linear_cache_specs()
        for index in graph.linear_indices:
            graph_inputs[f"conv_in_{index}"] = linear_specs.conv
            graph_inputs[f"state_in_{index}"] = linear_specs.state
    if ks.uses_qsa:
        if ks.qsa_block_spec is not None:
            k_port, v_port, v_tail_port = ks.qsa_block_spec.inputs[5:8]
            index_k_port = ks.qsa_block_spec.inputs[10]
        else:
            assert ks.qsa_prefill_spec is not None
            k_port, v_port, v_tail_port = ks.qsa_prefill_spec.inputs[5:8]
            from tiiny_kernels.ops.attention.qsa.ports import INDEX_HISTORY

            index_k_port = INDEX_HISTORY
        assert ks.qsa_pool_spec is not None
        index_tail_port = ks.qsa_pool_spec.inputs[2]
        for index in graph.full_indices:
            graph_inputs[f"key_cache_{index}"] = k_port.spec()
            graph_inputs[f"value_cache_{index}"] = v_port.spec()
            graph_inputs[f"value_tail_{index}"] = v_tail_port.spec()
            graph_inputs[f"index_k_{index}"] = index_k_port.spec()
            graph_inputs[f"index_tail_{index}"] = index_tail_port.spec()
    elif ks.uses_causal_attention:
        assert ks.causal_attn_spec is not None
        k_port, v_port, v_tail_port = ks.causal_attn_spec.inputs[5:8]
        for index in graph.full_indices:
            graph_inputs[f"key_cache_{index}"] = k_port.spec()
            graph_inputs[f"value_cache_{index}"] = v_port.spec()
            graph_inputs[f"value_tail_{index}"] = v_tail_port.spec()

    builder = tir.GraphBuilder(graph_inputs)
    in_map = dict(zip(graph_inputs, builder.inputs, strict=True))
    h_in = in_map["hidden"]
    t_ids = in_map["time_position_ids"]
    h_ids = in_map["height_position_ids"]
    w_ids = in_map["width_position_ids"]
    valid_h = in_map["valid"]
    current_h = in_map["current"]
    mask_h = in_map["linear_mask"]
    ple_emb_h = in_map.get("ple_embedding")
    ple_conv_in_h = in_map.get("ple_conv_in")

    moe_calls: dict[int, Any] = {}
    if ks.uses_moe:
        assert ks.moe_spec is not None
        moe_workspaces = tuple(builder.buffer(port.spec()) for port in ks.moe_spec.workspaces)
        for index in range(config.num_hidden_layers):
            weights = {role: packed_tables[index, role].binding(ks.moe_spec, role) for role, _ in ks.moe_spec.weights}
            moe_calls[index] = bind_graph(builder, ks.moe_stage, weights=weights, workspaces=moe_workspaces)

    gdn_decode_call = bind_graph(builder, ks.gdn_decode_stage) if (s == 1 and ks.uses_gdn_decode) else None
    causal_call = bind_graph(builder, ks.causal_attn_stage) if ks.uses_causal_attention else None
    qsa_pool_call = bind_graph(builder, ks.qsa_pool_stage) if ks.uses_qsa else None
    qsa_block_call = (
        bind_graph(builder, ks.qsa_block_stage) if (ks.uses_qsa and ks.qsa_block_stage is not None) else None
    )
    qsa_append_call = (
        bind_graph(builder, ks.qsa_append_stage) if (ks.uses_qsa and ks.qsa_append_stage is not None) else None
    )
    qsa_select_call = (
        bind_graph(builder, ks.qsa_select_stage) if (ks.uses_qsa and ks.qsa_select_stage is not None) else None
    )
    qsa_prefill_call = (
        bind_graph(builder, ks.qsa_prefill_stage) if (ks.uses_qsa and ks.qsa_prefill_stage is not None) else None
    )

    hyper = builder.call(expand_stage, h_in, outputs=1)
    cos, sin = builder.call(rope_stage, t_ids, h_ids, w_ids, outputs=2)

    conv_outputs: list[tir.TensorHandle] = []
    state_outputs: list[tir.TensorHandle] = []
    ple_conv_out_h: tir.TensorHandle | None = None

    for index, (kind, entry) in enumerate(zip(config.layer_types, layer_stages, strict=True)):
        if kind == "linear_attention" and index == ple_idx:
            hyper, ple_conv_out_h = builder.call(
                entry["ple"], hyper, ple_emb_h, ple_conv_in_h, mask_h, current_h, outputs=2
            )
        if kind == "linear_attention":
            if s == 1 and gdn_decode_call is not None:
                attn_inj, q, k, v, gate, beta, z, conv_out = builder.call(
                    entry["gdn_pre"], hyper, in_map[f"conv_in_{index}"], mask_h, current_h, outputs=8
                )
                state_out, core = gdn_decode_call(
                    q, k, v, gate, beta, in_map[f"state_in_{index}"], outputs=2, stage_name=f"q4_l{index}_gdr"
                )
                conv_outputs.append(conv_out)
                state_outputs.append(state_out)
                if ks.uses_moe:
                    residual, mlp_inj, mlp_x, router_logits = builder.call(
                        entry["gdn_post_route"], hyper, core, z, mask_h, attn_inj, outputs=4
                    )
                    mlp_out = moe_calls[index](mlp_x, router_logits, stage_name=f"q4_l{index}_moe")
                    hyper = builder.call(inject_stage, residual, mlp_out, mlp_inj, outputs=1)
                else:
                    hyper = builder.call(entry["gdn_post_mlp"], hyper, core, z, mask_h, attn_inj, outputs=1)
            else:
                if s == 1:
                    attn_inj, attn_out, conv_out, state_out = builder.call(
                        entry["linear_native"], hyper, mask_h, current_h, outputs=4
                    )
                    state_outputs.append(state_out)
                else:
                    attn_inj, attn_out, conv_out = builder.call(
                        entry["linear_native"], hyper, mask_h, current_h, outputs=3
                    )
                conv_outputs.append(conv_out)
                if ks.uses_moe:
                    residual, mlp_inj, mlp_x, router_logits = builder.call(
                        entry["post_attn_route"], hyper, attn_out, attn_inj, outputs=4
                    )
                    mlp_out = moe_calls[index](mlp_x, router_logits, stage_name=f"q4_l{index}_moe")
                    hyper = builder.call(inject_stage, residual, mlp_out, mlp_inj, outputs=1)
                else:
                    hyper = builder.call(entry["post_attn_mlp"], hyper, attn_out, attn_inj, outputs=1)
        else:
            if ks.uses_qsa:
                attn_inj, q, k, v, gate, iq, raw_k = builder.call(entry["qsa_proj"], hyper, cos, sin, outputs=7)
                assert qsa_pool_call is not None
                pooled = qsa_pool_call(
                    raw_k, valid_h, in_map[f"index_tail_{index}"], stage_name=f"q4_l{index}_qsa_pool"
                )
                keys = builder.call(entry["qsa_keys"], pooled, outputs=1)
                if qsa_block_call is not None:
                    context = qsa_block_call(
                        q,
                        k,
                        v,
                        valid_h,
                        current_h,
                        in_map[f"key_cache_{index}"],
                        in_map[f"value_cache_{index}"],
                        in_map[f"value_tail_{index}"],
                        iq,
                        keys,
                        in_map[f"index_k_{index}"],
                        stage_name=f"q4_l{index}_qsa_block",
                    )
                else:
                    assert qsa_append_call is not None
                    assert qsa_select_call is not None
                    assert qsa_prefill_call is not None
                    queries = qsa_append_call(
                        iq, keys, valid_h, in_map[f"index_k_{index}"], stage_name=f"q4_l{index}_qsa_append"
                    )
                    flags = qsa_select_call(
                        queries, in_map[f"index_k_{index}"], valid_h, stage_name=f"q4_l{index}_qsa_select"
                    )
                    context = qsa_prefill_call(
                        q,
                        k,
                        v,
                        valid_h,
                        current_h,
                        in_map[f"key_cache_{index}"],
                        in_map[f"value_cache_{index}"],
                        in_map[f"value_tail_{index}"],
                        flags,
                        stage_name=f"q4_l{index}_qsa_prefill",
                    )
                if ks.uses_moe:
                    residual, mlp_inj, mlp_x, router_logits = builder.call(
                        entry["attn_out_route"], hyper, context, gate, attn_inj, outputs=4
                    )
                    mlp_out = moe_calls[index](mlp_x, router_logits, stage_name=f"q4_l{index}_moe")
                    hyper = builder.call(inject_stage, residual, mlp_out, mlp_inj, outputs=1)
                else:
                    hyper = builder.call(entry["attn_out_mlp"], hyper, context, gate, attn_inj, outputs=1)
            elif causal_call is not None:
                attn_inj, q, k, v, gate = builder.call(entry["causal_proj"], hyper, cos, sin, outputs=5)
                context = causal_call(
                    q,
                    k,
                    v,
                    valid_h,
                    current_h,
                    in_map[f"key_cache_{index}"],
                    in_map[f"value_cache_{index}"],
                    in_map[f"value_tail_{index}"],
                    stage_name=f"q4_l{index}_causal_attn",
                )
                if ks.uses_moe:
                    residual, mlp_inj, mlp_x, router_logits = builder.call(
                        entry["attn_out_route"], hyper, context, gate, attn_inj, outputs=4
                    )
                    mlp_out = moe_calls[index](mlp_x, router_logits, stage_name=f"q4_l{index}_moe")
                    hyper = builder.call(inject_stage, residual, mlp_out, mlp_inj, outputs=1)
                else:
                    hyper = builder.call(entry["attn_out_mlp"], hyper, context, gate, attn_inj, outputs=1)
            else:
                attn_inj, attn_out = builder.call(
                    entry["attn_native"], hyper, valid_h, current_h, cos, sin, outputs=2
                )
                if ks.uses_moe:
                    residual, mlp_inj, mlp_x, router_logits = builder.call(
                        entry["post_attn_route"], hyper, attn_out, attn_inj, outputs=4
                    )
                    mlp_out = moe_calls[index](mlp_x, router_logits, stage_name=f"q4_l{index}_moe")
                    hyper = builder.call(inject_stage, residual, mlp_out, mlp_inj, outputs=1)
                else:
                    hyper = builder.call(entry["post_attn_mlp"], hyper, attn_out, attn_inj, outputs=1)

    short: dict[str, tir.TensorHandle] = {}
    if graph.shortlist:
        logits, short["short_scores"], short["short_ids"] = builder.call(head_stage, hyper, current_h, outputs=3)
    else:
        logits = builder.call(head_stage, hyper, current_h, outputs=1)
    outputs: dict[str, tir.TensorHandle] = {"logits": logits}
    if ple_conv_out_h is not None:
        outputs["ple_conv_out"] = ple_conv_out_h
    outputs.update((f"conv_{index}", value) for index, value in zip(graph.linear_indices, conv_outputs, strict=True))
    if s == 1:
        outputs.update(
            (f"state_{index}", value) for index, value in zip(graph.linear_indices, state_outputs, strict=True)
        )
    outputs.update(short)
    program = builder.build(outputs)
    validate_writes(program)
    return Qwen4MoeBuild(program, registry, packed_weights=tuple(packed_tables.values()))
