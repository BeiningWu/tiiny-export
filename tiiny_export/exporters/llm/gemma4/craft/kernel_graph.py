"""tiiny-kernels split-stage wrappers and kernel-view model for Gemma4."""

from __future__ import annotations

from tiiny_craft import (
    CheckpointBinding,
    Tensor,
    TensorTransform,
    add,
    component,
    constant,
    div,
    gather,
    mul,
    nn,
    program,
    sub,
    tanh,
)

from .model import (
    CachePorts,
    Gemma4DecoderLayer,
    Gemma4Head,
    SharedPorts,
)


class Gemma4AttnNormStage(nn.Model):
    def __init__(self, layer: Gemma4DecoderLayer) -> None:
        self.input_layernorm = layer.input_layernorm
        self.self_attn = layer.self_attn
        self.post_attention_layernorm = layer.post_attention_layernorm
        self.pre_feedforward_layernorm_2 = layer.pre_feedforward_layernorm_2
        self.router = layer.router

    @component
    def forward(
        self, hidden: Tensor, ports: CachePorts[Tensor], shared: SharedPorts[Tensor]
    ) -> tuple[Tensor, Tensor, Tensor]:
        attended = add(
            hidden, self.post_attention_layernorm(self.self_attn(self.input_layernorm(hidden), ports, shared))
        )
        return (
            attended,
            self.pre_feedforward_layernorm_2(attended),
            self.router(attended),
        )


class Gemma4DenseMlpStage(nn.Model):
    def __init__(self, layer: Gemma4DecoderLayer) -> None:
        self.pre_feedforward_layernorm = layer.pre_feedforward_layernorm
        self.mlp = layer.mlp
        self.post_feedforward_layernorm_1 = layer.post_feedforward_layernorm_1

    @component
    def forward(self, attended: Tensor) -> Tensor:
        return self.post_feedforward_layernorm_1(self.mlp(self.pre_feedforward_layernorm(attended)))


class Gemma4PostAttnRouteStage(nn.Model):
    def __init__(self, layer: Gemma4DecoderLayer) -> None:
        self.pre_feedforward_layernorm_2 = layer.pre_feedforward_layernorm_2
        self.router = layer.router

    @component
    def forward(self, attended: Tensor) -> tuple[Tensor, Tensor]:
        return (
            self.pre_feedforward_layernorm_2(attended),
            self.router(attended),
        )


class Gemma4RoutedPostMoeStage(nn.Model):
    def __init__(self, layer: Gemma4DecoderLayer) -> None:
        self.experts = layer.experts
        self.post_feedforward_layernorm_2 = layer.post_feedforward_layernorm_2
        self.post_feedforward_layernorm = layer.post_feedforward_layernorm
        self.layer_scalar = nn.Parameter((128,))
        self.set_checkpoint_bindings(
            layer.expert_bindings
            | {
                "layer_scalar": CheckpointBinding(
                    "layer_scalar", transforms=(TensorTransform.pad(axis=0, before=0, after=127),)
                )
            }
        )

    @component
    def forward(self, moe_hidden: Tensor, probs: Tensor, attended: Tensor, dense: Tensor) -> Tensor:
        routed = self.experts(moe_hidden, probs)
        value = add(dense, self.post_feedforward_layernorm_2(routed))
        return mul(add(attended, self.post_feedforward_layernorm(value)), constant(self.layer_scalar.value()))


class Gemma4HeadDirect(nn.Model):
    def __init__(self, config, *, bits):
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bits=bits, bias=False)
        self.cap = config.final_logit_softcapping
        self.set_checkpoint_bindings(
            {
                "norm.weight": CheckpointBinding(f"{config.checkpoint_prefix}.norm.weight", absolute=True),
                "lm_head.weight": CheckpointBinding(config.head_source, absolute=True),
            }
        )

    @component(checkpoint="")
    def forward(self, hidden: Tensor, current: Tensor) -> Tensor:
        logits = self.lm_head(self.norm(gather(hidden, sub(current, 1), dim=1)))
        return logits if self.cap is None else mul(tanh(div(logits, self.cap)), self.cap)


class Gemma4KernelModel(nn.Module):
    """Per-layer attn_norm / dense_mlp / post-MoE split view for tiiny-kernels."""

    def __init__(
        self,
        config,
        *,
        sequence_length,
        context_length,
        precision,
    ):
        if not config.enable_moe_block:
            raise ValueError("Gemma4KernelModel requires an MoE model config")
        layers = tuple(
            Gemma4DecoderLayer(
                config, index, sequence_length=sequence_length, context_length=context_length, precision=precision
            )
            for index in range(config.num_hidden_layers)
        )
        prefix = f"{config.checkpoint_prefix}.layers"
        self.layer_attn_norm = nn.ModuleList(
            tuple(Gemma4AttnNormStage(layer) for layer in layers), checkpoint=prefix
        )
        self.layer_dense_mlp = nn.ModuleList(
            tuple(Gemma4DenseMlpStage(layer) for layer in layers), checkpoint=prefix
        )
        self.layer_experts = nn.ModuleList(
            tuple(Gemma4RoutedPostMoeStage(layer) for layer in layers), checkpoint=prefix
        )
        self.head = Gemma4Head(config, bits=precision.head_weights)

    @program
    def forward(self, hidden: Tensor, caches: tuple[CachePorts[Tensor], ...], shared: SharedPorts[Tensor]) -> Tensor:
        for attn_norm, dense_mlp, experts, cache in zip(
            self.layer_attn_norm, self.layer_dense_mlp, self.layer_experts, caches, strict=True
        ):
            attended, moe_hidden, probs = attn_norm(hidden, cache, shared)
            dense = dense_mlp(attended)
            hidden = experts(moe_hidden, probs, attended, dense)
        return self.head(hidden, shared)
