"""D3 text layers for causal Gated DeltaNet, bidirectional attention and decision readout."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Generic, TypeVar

import tiiny_ir as tir

from tiiny_craft import (
    CheckpointBinding,
    DynamicSlice,
    GDRBlockTriInverse,
    GDRChunkScan,
    Normalization,
    RoPE,
    SSFPLinear,
    Tensor,
    TensorTransform,
    add,
    concat,
    exp,
    full,
    gather,
    matmul,
    mul,
    nn,
    repeat_interleave,
    reshape,
    sub,
    transpose,
)
from tiiny_craft.ops.activation import lut_activation
from tiiny_craft.ops.tensor import slice_tensor
from tiiny_craft.weights.ssfp import SSFPLinearWeights
from tiiny_export.exporters.common.craft.attention import pack_kv_if_hmfp8, validate_kv_precision

from ..specs import NUM_ANSWER_CODES


T = TypeVar("T")


def _activation(value: Tensor, kind: str) -> Tensor:
    table = tir.constant(f"model.activation.{kind}", tir.TensorSpec((280,)))
    return lut_activation(value, table, kind=kind)


@dataclass(frozen=True)
class GDNCachePorts(Generic[T]):
    """Convolution history and scan state carried between windows of one layer."""

    conv: T
    state: T


@dataclass(frozen=True)
class D3CraftConfig:
    """Backbone dimensions from the local D3 checkpoint."""

    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    vocab_size: int
    max_position_embeddings: int
    rope_theta: float
    rotary_dim: int
    mrope_section: tuple[int, int, int]
    hidden_act: str
    layer_types: tuple[str, ...]
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    full_attention_interval: int

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> "D3CraftConfig":
        from transformers import AutoConfig

        hf = AutoConfig.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)
        text = getattr(hf, "text_config", hf)
        if getattr(hf, "model_type", None) != "qwen3_5" or getattr(text, "model_type", None) != "qwen3_5_text":
            raise ValueError(f"{model_dir}: expected a dense qwen3_5 text checkpoint")
        rope = getattr(text, "rope_parameters", None)
        if not isinstance(rope, dict):
            rope = dict(getattr(text, "rope_scaling", None) or {})
        rotary_dim = int(text.head_dim * float(rope.get("partial_rotary_factor", 1.0)))
        return cls(
            hidden_size=int(text.hidden_size),
            intermediate_size=int(text.intermediate_size),
            num_hidden_layers=int(text.num_hidden_layers),
            num_attention_heads=int(text.num_attention_heads),
            num_key_value_heads=int(text.num_key_value_heads),
            head_dim=int(text.head_dim),
            rms_norm_eps=float(text.rms_norm_eps),
            vocab_size=int(text.vocab_size),
            max_position_embeddings=int(text.max_position_embeddings),
            rope_theta=float(rope.get("rope_theta", 10000000.0)),
            rotary_dim=rotary_dim,
            mrope_section=tuple(int(v) for v in rope.get("mrope_section", (11, 11, 10))),
            hidden_act=str(getattr(text, "hidden_act", "silu")),
            layer_types=tuple(getattr(text, "layer_types", ())),
            linear_num_key_heads=int(text.linear_num_key_heads),
            linear_num_value_heads=int(text.linear_num_value_heads),
            linear_key_head_dim=int(text.linear_key_head_dim),
            linear_value_head_dim=int(text.linear_value_head_dim),
            linear_conv_kernel_dim=int(text.linear_conv_kernel_dim),
            full_attention_interval=int(getattr(text, "full_attention_interval", 4)),
        )

    @property
    def linear_conv_dim(self) -> int:
        key_width = self.linear_num_key_heads * self.linear_key_head_dim
        value_width = self.linear_num_value_heads * self.linear_value_head_dim
        return 2 * key_width + value_width

    def __post_init__(self) -> None:
        problems: list[str] = []
        if self.hidden_act != "silu":
            problems.append(f"hidden_act={self.hidden_act!r}")
        if self.num_hidden_layers < 4 or self.num_hidden_layers % 4:
            problems.append("num_hidden_layers must be a positive multiple of four")
        group = ("linear_attention",) * 3 + ("full_attention",)
        if self.full_attention_interval != 4 or self.layer_types != group * (self.num_hidden_layers // 4):
            problems.append("expected groups of three linear attention layers followed by one full attention layer")
        if self.rotary_dim != 64 or self.mrope_section != (11, 11, 10):
            problems.append("only rotary_dim=64 and mrope_section=(11,11,10) are described")
        if self.head_dim % 2 or self.hidden_size % 64:
            problems.append("head/hidden alignment is invalid")
        if (
            min(self.num_key_value_heads, self.num_attention_heads) <= 0
            or self.num_attention_heads % self.num_key_value_heads
        ):
            problems.append("query heads must be a positive multiple of key/value heads")
        if self.head_dim <= self.rotary_dim:
            problems.append("D3 requires a non-rotary suffix in each attention head")
        if (self.linear_num_value_heads * self.linear_value_head_dim) % 64:
            problems.append("linear value width must be a multiple of 64")
        if self.linear_conv_kernel_dim != 4:
            problems.append("only conv kernel 4 is described")
        if self.linear_num_key_heads <= 0 or self.linear_num_value_heads <= 0:
            problems.append("linear head counts must be positive")
        elif self.linear_num_value_heads % self.linear_num_key_heads:
            problems.append("linear value heads must be a multiple of linear key heads")
        if problems:
            raise ValueError("unsupported D3 Craft export: " + "; ".join(problems))


class D3RMSNorm(nn.RMSNorm):
    def __init__(self, hidden_size: int, *, eps: float) -> None:
        super().__init__(hidden_size, eps=eps)
        self.weight = nn.Parameter(
            (hidden_size,), binding=CheckpointBinding("weight", transforms=(TensorTransform.add(1),))
        )


class D3Rope(nn.Model):
    def __init__(self, *, context_length: int, rotary_dim: int, sequence_length: int) -> None:
        self.context_length = context_length
        self.rotary_dim = rotary_dim
        self.sequence_length = sequence_length

    def forward(
        self,
        time_ids: Tensor,
        height_ids: Tensor,
        width_ids: Tensor,
    ) -> tuple[Tensor, Tensor]:
        width = self.rotary_dim
        cos_table = tir.constant("model.rotary.cos", tir.TensorSpec((self.context_length, width)))
        sin_table = tir.constant("model.rotary.sin", tir.TensorSpec((self.context_length, width)))
        mt = tir.constant("model.rotary.mask_t", tir.TensorSpec((width,)))
        mh = tir.constant("model.rotary.mask_h", tir.TensorSpec((width,)))
        mw = tir.constant("model.rotary.mask_w", tir.TensorSpec((width,)))
        mt = reshape(mt, (1, 1, width))
        mh = reshape(mh, (1, 1, width))
        mw = reshape(mw, (1, 1, width))
        ct = reshape(gather(cos_table, time_ids, dim=0), (1, 1, self.sequence_length, width))
        ch = reshape(gather(cos_table, height_ids, dim=0), (1, 1, self.sequence_length, width))
        cw = reshape(gather(cos_table, width_ids, dim=0), (1, 1, self.sequence_length, width))
        st = reshape(gather(sin_table, time_ids, dim=0), (1, 1, self.sequence_length, width))
        sh = reshape(gather(sin_table, height_ids, dim=0), (1, 1, self.sequence_length, width))
        sw = reshape(gather(sin_table, width_ids, dim=0), (1, 1, self.sequence_length, width))
        cos = add(add(mul(ct, mt), mul(ch, mh)), mul(cw, mw))
        sin = add(add(mul(st, mt), mul(sh, mh)), mul(sw, mw))
        return cos, sin


class D3DepthwiseConvTail(nn.Module):
    """Apply the four-tap depthwise convolution to cached and current tokens."""

    def __init__(self, channels: int, sequence_length: int) -> None:
        self.channels = channels
        self.sequence_length = sequence_length
        self.weight = nn.Parameter((channels, 1, 4))

    def forward(self, hidden: Tensor) -> Tensor:
        weight = self.weight.value()
        # The four-slot history includes one older token than the first convolution needs.
        output = mul(
            slice_tensor(hidden, 2, 1, 1 + self.sequence_length),
            reshape(slice_tensor(weight, 2, 0, 1), (1, self.channels, 1)),
        )
        for index in range(1, 4):
            output = add(
                output,
                mul(
                    slice_tensor(hidden, 2, 1 + index, 1 + index + self.sequence_length),
                    reshape(slice_tensor(weight, 2, index, index + 1), (1, self.channels, 1)),
                ),
            )
        return output


class D3LinearAttention(nn.Module):
    """The native Gated DeltaNet chunk scan updates recurrent state in place."""

    def __init__(
        self,
        config: D3CraftConfig,
        *,
        sequence_length: int,
        bits: int,
    ) -> None:
        if sequence_length <= 0 or sequence_length % 64:
            raise ValueError("D3 Gated DeltaNet window length must be a positive multiple of 64")
        self.sequence_length = sequence_length
        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.k_dim = config.linear_key_head_dim
        self.v_dim = config.linear_value_head_dim
        self.conv_dim = config.linear_conv_dim
        hidden = config.hidden_size
        self.in_proj_qkv = nn.SSFPLinear(hidden, self.conv_dim, bits=bits, bias=False)
        self.in_proj_z = nn.SSFPLinear(hidden, self.num_v_heads * self.v_dim, bits=bits, bias=False)
        # Fuse the two 48-row gate projections so the output width is aligned for packing.
        self.in_proj_ba = nn.Linear(hidden, 2 * self.num_v_heads, bits=bits, bias=False)
        self.out_proj = nn.SSFPLinear(self.num_v_heads * self.v_dim, hidden, bits=bits, bias=False)
        self.conv1d = D3DepthwiseConvTail(self.conv_dim, sequence_length)
        self.conv_cache_slice = DynamicSlice(valid_length=4, axes=2)
        self.norm = nn.RMSNorm(self.v_dim, eps=config.rms_norm_eps)
        self.A_log = nn.Parameter((self.num_v_heads,))
        self.dt_bias = nn.Parameter((self.num_v_heads,))
        self.norm_l2 = Normalization(p=2, dim=-1, eps=5e-5)
        self.cumsum = SSFPLinear(64, 64, bits=bits)
        self.chunk_inverse = GDRBlockTriInverse(chunk_size=64, block_size=8)
        self.chunk_scan = GDRChunkScan(
            num_chunks=sequence_length // 64,
            num_heads=self.num_v_heads,
            k_head_dim=self.k_dim,
            v_head_dim=self.v_dim,
            chunk_size=64,
        )
        self._configure_bindings()

    def _configure_bindings(self) -> None:
        self.set_checkpoint_bindings(
            {
                "in_proj_ba.weight": CheckpointBinding(
                    ("in_proj_b.weight", "in_proj_a.weight"),
                    transforms=(TensorTransform("concat", (0,)),),
                ),
            }
        )

    def forward(
        self,
        hidden: Tensor,
        ports: GDNCachePorts[Tensor],
        linear_mask: Tensor,
        current: Tensor,
    ) -> tuple[Tensor, Tensor]:
        s = self.sequence_length
        nv, dk, dv = self.num_v_heads, self.k_dim, self.v_dim
        mask = reshape(linear_mask, (1, s, 1))
        hidden = mul(hidden, mask)
        qkv = self.in_proj_qkv.forward(hidden)
        z = reshape(self.in_proj_z.forward(hidden), (1, s, nv, dv))
        ba = self.in_proj_ba(hidden)
        b = slice_tensor(ba, 2, 0, nv)
        a = slice_tensor(ba, 2, nv, 2 * nv)
        mixed = transpose(qkv, (0, 2, 1))
        cache_input = concat((ports.conv, mixed), 2)
        conv = self.conv1d.forward(cache_input)
        conv = _activation(conv, "silu")
        cache_out = self.conv_cache_slice(cache_input, current)
        mixed = transpose(conv, (0, 2, 1))
        key_width = self.num_k_heads * dk
        query = reshape(slice_tensor(mixed, 2, 0, key_width), (1, s, self.num_k_heads, dk))
        key = reshape(slice_tensor(mixed, 2, key_width, 2 * key_width), (1, s, self.num_k_heads, dk))
        value = reshape(slice_tensor(mixed, 2, 2 * key_width, self.conv_dim), (1, s, nv, dv))
        if nv != self.num_k_heads:
            query = repeat_interleave(query, nv // self.num_k_heads, dim=2)
            key = repeat_interleave(key, nv // self.num_k_heads, dim=2)
        mask_qkv = reshape(linear_mask, (1, s, 1, 1))
        value = mul(value, mask_qkv)
        query = mul(self.norm_l2(query), mask_qkv)
        query = mul(query, tir.constant("model.gdn.chunk_scale", tir.TensorSpec((1,))))
        key = mul(self.norm_l2(key), mask_qkv)
        beta = mul(_activation(b, "sigmoid"), mask)
        gate = mul(
            mul(exp(reshape(self.A_log.value(), (1, 1, nv))), _activation(add(a, self.dt_bias.value()), "softplus")),
            tir.constant("model.gdn.minus_one", tir.TensorSpec((1,))),
        )
        gate = mul(gate, mask)
        query = transpose(query, (0, 2, 1, 3))
        key = transpose(key, (0, 2, 1, 3))
        value = transpose(value, (0, 2, 1, 3))
        beta = transpose(beta, (0, 2, 1))
        gate = transpose(gate, (0, 2, 1))
        nchunks = s // 64
        query = reshape(query, (1, nv, nchunks, 64, dk))
        key = reshape(key, (1, nv, nchunks, 64, dk))
        value = reshape(value, (1, nv, nchunks, 64, dv))
        beta = reshape(beta, (1, nv, nchunks, 64))
        gate = reshape(gate, (1, nv, nchunks, 64))
        g = self.cumsum(
            gate,
            SSFPLinearWeights(
                tir.constant("model.gdn.cumsum.mantissa", tir.TensorSpec((1, 64, 64), "int8")),
                tir.constant("model.gdn.cumsum.scale", tir.TensorSpec((1, 1, 64))),
            ),
        )
        mask_incl = tir.constant("model.gdn.mask_incl", tir.TensorSpec((64, 64)))
        mask_strict = tir.constant("model.gdn.mask_strict", tir.TensorSpec((64, 64)))
        gi = reshape(g, (1, nv, nchunks, 64, 1))
        gj = reshape(g, (1, nv, nchunks, 1, 64))
        decay = mul(_activation(mul(sub(gi, gj), mask_incl), "exp"), mask_incl)
        beta = reshape(beta, (1, nv, nchunks, 64, 1))
        v_beta = mul(value, beta)
        k_beta = mul(key, beta)
        attn = mul(matmul(k_beta, transpose(key, (0, 1, 2, 4, 3))), decay)
        attn = mul(attn, mask_strict)
        attn = mul(attn, tir.constant("model.gdn.minus_one", tir.TensorSpec((1,))))
        eye = tir.constant(
            "model.gdn.eye8",
            tir.TensorSpec((nv * nchunks * 8, 8, 8)),
        )
        attn = self.chunk_inverse(attn, eye)
        v_new = matmul(attn, v_beta)
        k_cum = matmul(attn, mul(k_beta, reshape(_activation(g, "exp"), (1, nv, nchunks, 64, 1))))
        core = self.chunk_scan(query, key, v_new, k_cum, decay, mask_incl, g, ports.state)
        core = transpose(reshape(core, (1, nv, s, dv)), (0, 2, 1, 3))
        core = mul(self.norm.forward(core), _activation(z, "silu"))
        core = reshape(core, (1, s, nv * dv))
        output = mul(self.out_proj.forward(core), mask)
        return output, cache_out


class D3MLP(nn.Module):
    def __init__(self, config: D3CraftConfig, *, bits: int) -> None:
        self.gate_proj = nn.SSFPLinear(config.hidden_size, config.intermediate_size, bits=bits, bias=False)
        self.up_proj = nn.SSFPLinear(config.hidden_size, config.intermediate_size, bits=bits, bias=False)
        self.down_proj = nn.SSFPLinear(config.intermediate_size, config.hidden_size, bits=bits, bias=False)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.down_proj.forward(
            mul(_activation(self.gate_proj.forward(hidden), "silu"), self.up_proj.forward(hidden))
        )


class D3ResetGDN(nn.Model):
    """Initialize the history and writable scan state once per GDN layer."""

    def __init__(self, config: D3CraftConfig) -> None:
        self.conv_shape = (1, config.linear_conv_dim, config.linear_conv_kernel_dim)
        self.state_shape = (1, config.linear_num_value_heads, config.linear_key_head_dim, config.linear_value_head_dim)

    def forward(self, trigger: Tensor) -> tuple[Tensor, Tensor]:
        del trigger
        return full(self.conv_shape, 0, dtype="float16"), full(self.state_shape, 0, dtype="float16")


class D3LinearLayer(nn.Model):
    """One right-padded GDN window. The binary mask selects the first ``current`` tokens."""

    def __init__(self, config: D3CraftConfig, *, sequence_length: int, bits: int, ffn_bits: int) -> None:
        self.input_layernorm = D3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.linear_attn = D3LinearAttention(config, sequence_length=sequence_length, bits=bits)
        self.post_attention_layernorm = D3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = D3MLP(config, bits=ffn_bits)

    def forward(
        self,
        hidden: Tensor,
        linear_mask: Tensor,
        current: Tensor,
        conv_history: Tensor,
        state: Tensor,
    ) -> tuple[Tensor, Tensor]:
        ports = GDNCachePorts(conv_history, state)
        attended, conv = self.linear_attn.forward(self.input_layernorm.forward(hidden), ports, linear_mask, current)
        attended = add(hidden, attended)
        return add(attended, self.mlp.forward(self.post_attention_layernorm.forward(attended))), conv


class _D3FullQKV(nn.Module):
    def __init__(self, config: D3CraftConfig, *, sequence_length: int, bits: int) -> None:
        self.sequence_length = sequence_length
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.rotary_dim = config.rotary_dim
        hidden = config.hidden_size
        self.q_proj = nn.SSFPLinear(hidden, 2 * self.num_heads * self.head_dim, bits=bits, bias=False)
        self.k_proj = nn.SSFPLinear(hidden, self.num_kv_heads * self.head_dim, bits=bits, bias=False)
        self.v_proj = nn.SSFPLinear(hidden, self.num_kv_heads * self.head_dim, bits=bits, bias=False)
        self.q_norm = D3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = D3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.rope = RoPE()

    def _rotate(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        x = transpose(x, (0, 2, 1, 3))
        rotated = self.rope(slice_tensor(x, 3, 0, self.rotary_dim), cos, sin)
        return concat((rotated, slice_tensor(x, 3, self.rotary_dim, self.head_dim)), 3)

    def forward(self, hidden: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        s, h, d = self.sequence_length, self.num_heads, self.head_dim
        # Each query head owns the next d gate channels in the fused projection.
        qg = reshape(self.q_proj(hidden), (1, s, h, 2 * d))
        query = self.q_norm(slice_tensor(qg, 3, 0, d))
        gate = reshape(slice_tensor(qg, 3, d, 2 * d), (1, s, h * d))
        key = self.k_norm(reshape(self.k_proj(hidden), (1, s, self.num_kv_heads, d)))
        value = transpose(reshape(self.v_proj(hidden), (1, s, self.num_kv_heads, d)), (0, 2, 1, 3))
        return self._rotate(query, cos, sin), self._rotate(key, cos, sin), value, gate


class D3FullProjection(nn.Model):
    """Write one active window of scaled Q, packed KV and output gates."""

    def __init__(self, config: D3CraftConfig, *, sequence_length: int, bits: int, kv_precision: str) -> None:
        self.sequence_length = sequence_length
        self.scale = config.head_dim**-0.5
        self.kv_precision = validate_kv_precision(kv_precision)
        self.input_layernorm = D3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = _D3FullQKV(config, sequence_length=sequence_length, bits=bits)

    def forward(
        self, hidden: Tensor, cos: Tensor, sin: Tensor, linear_mask: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        query, key, value, gate = self.self_attn(self.input_layernorm(hidden), cos, sin)
        keep = reshape(linear_mask, (1, 1, self.sequence_length, 1))
        key, value = pack_kv_if_hmfp8(mul(key, keep), mul(value, keep), kv_precision=self.kv_precision)
        gate = mul(gate, reshape(linear_mask, (1, self.sequence_length, 1)))
        # Fold scaling into the window mask to avoid scaling the entire Q capacity.
        return mul(query, mul(keep, self.scale)), key, value, gate


class D3FullPostAttention(nn.Model):
    """Apply the per-head gate and the two residual branches after global attention."""

    def __init__(self, config: D3CraftConfig, *, sequence_length: int, bits: int, ffn_bits: int) -> None:
        self.sequence_length = sequence_length
        self.inner = config.num_attention_heads * config.head_dim
        self.o_proj = nn.SSFPLinear(self.inner, config.hidden_size, bits=bits, bias=False)
        self.set_checkpoint_bindings({"o_proj.weight": CheckpointBinding("self_attn.o_proj.weight")})
        self.post_attention_layernorm = D3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = D3MLP(config, bits=ffn_bits)

    def forward(self, hidden: Tensor, context: Tensor, gate: Tensor) -> Tensor:
        merged = reshape(transpose(context, (0, 2, 1, 3)), (1, self.sequence_length, self.inner))
        attended = add(hidden, self.o_proj(mul(merged, _activation(gate, "sigmoid"))))
        return add(attended, self.mlp(self.post_attention_layernorm(attended)))


class D3Readout(nn.Model):
    """Score D3 answer codes at the last valid position of a right-padded prompt."""

    # D3 code-readout v1 uses a fixed codebook. Each question uses its first N rows.
    num_codes = NUM_ANSWER_CODES

    def __init__(self, config: D3CraftConfig, *, bits: int) -> None:
        self.norm = D3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.readout = nn.Linear(config.hidden_size, self.num_codes, bits=bits, bias=False)
        self._configure_bindings()

    def _configure_bindings(self) -> None:
        self.set_checkpoint_bindings(
            {
                "norm.weight": CheckpointBinding(
                    "language_model.norm.weight", transforms=(TensorTransform.add(1),), absolute=True
                ),
                "readout.weight": CheckpointBinding("readout.weight", absolute=True),
            }
        )

    def forward(self, hidden: Tensor, active_tokens: Tensor) -> Tensor:
        """Return [1, 1, 255] logits before option selection and temperature scaling."""
        last = gather(hidden, sub(active_tokens, 1), dim=1)
        return self.readout(self.norm(last))
