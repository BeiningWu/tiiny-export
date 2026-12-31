"""tiiny-kernels split-stage wrappers and kernel-view model for Qwen3-MoE."""

from __future__ import annotations

from tiiny_craft import CheckpointBinding, Tensor, TensorTransform, add, component, gather, nn, program, softmax, sub

from .model import (
    CachePorts,
    Qwen3MoeCraftConfig,
    Qwen3MoeDecoderLayer,
    Qwen3MoeHead,
    SharedPorts,
)


class Qwen3MoeAttendRouteStage(nn.Model):
    def __init__(self, layer: Qwen3MoeDecoderLayer) -> None:
        self.input_layernorm = layer.input_layernorm
        self.self_attn = layer.self_attn
        self.post_attention_layernorm = layer.post_attention_layernorm
        self.gate = layer.mlp.gate
        self.last_token = layer.last_token
        self.rotary_cos = layer.rotary_cos
        self.rotary_sin = layer.rotary_sin
        self.set_checkpoint_bindings({"gate.weight": CheckpointBinding("mlp.gate.weight")})

    @component
    def forward(
        self, hidden: Tensor, ports: CachePorts[Tensor], shared: SharedPorts[Tensor]
    ) -> tuple[Tensor, Tensor, Tensor]:
        attended = add(hidden, self.self_attn.forward(self.input_layernorm(hidden), ports, shared))
        if self.last_token:
            attended = gather(attended, sub(shared.current, 1), dim=1)
        normalized = self.post_attention_layernorm(attended)
        return attended, normalized, softmax(self.gate(normalized), dim=-1)


class Qwen3MoeFusedExpertsStage(nn.Model):
    def __init__(self, layer: Qwen3MoeDecoderLayer) -> None:
        self.experts = layer.mlp.experts
        self.set_checkpoint_bindings(
            {
                f"experts.{projection}.weight": CheckpointBinding(
                    tuple(f"mlp.experts.{expert}.{projection}_proj.weight" for expert in range(layer.mlp.num_experts)),
                    transforms=(TensorTransform.stack(),),
                )
                for projection in ("gate", "up", "down")
            }
        )

    @component
    def forward(self, normalized: Tensor, probs: Tensor, attended: Tensor) -> Tensor:
        return add(attended, self.experts(normalized, probs))


class Qwen3MoeFinalRouteStage(nn.Model):
    def __init__(self, layer: Qwen3MoeDecoderLayer) -> None:
        self.post_attention_layernorm = layer.post_attention_layernorm
        self.gate = layer.mlp.gate
        self.set_checkpoint_bindings({"gate.weight": CheckpointBinding("mlp.gate.weight")})

    @component
    def forward(self, attended: Tensor, current: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        last = gather(attended, sub(current, 1), dim=1)
        normalized = self.post_attention_layernorm(last)
        return last, normalized, softmax(self.gate(normalized), dim=-1)


class Qwen3MoeKernelModel(nn.Module):
    """Per-layer attend+route / residual-fused MoE split view for tiiny-kernels."""

    def __init__(
        self,
        config: Qwen3MoeCraftConfig,
        *,
        sequence_length: int,
        context_length: int,
        attention_bits: int,
        moe_bits: int,
        head_bits: int,
        attention_qkvp_bits: int,
    ) -> None:
        layers = tuple(
            Qwen3MoeDecoderLayer(
                config,
                sequence_length=sequence_length,
                context_length=context_length,
                attention_bits=attention_bits,
                moe_bits=moe_bits,
                attention_qkvp_bits=attention_qkvp_bits,
                last_token=index == config.num_hidden_layers - 1,
            )
            for index in range(config.num_hidden_layers)
        )
        self.layer_attend = nn.ModuleList(
            tuple(Qwen3MoeAttendRouteStage(layer) for layer in layers), checkpoint="model.layers"
        )
        self.layer_experts = nn.ModuleList(
            tuple(Qwen3MoeFusedExpertsStage(layer) for layer in layers), checkpoint="model.layers"
        )
        self.head = Qwen3MoeHead(config, bits=head_bits)

    @program
    def forward(self, hidden: Tensor, caches: tuple[CachePorts[Tensor], ...], shared: SharedPorts[Tensor]) -> Tensor:
        for attend, experts, cache in zip(self.layer_attend, self.layer_experts, caches, strict=True):
            attended, normalized, probs = attend(hidden, cache, shared)
            hidden = experts(normalized, probs, attended)
        return self.head(hidden)
