"""tiiny-kernels split-stage wrappers, kernel-view models, and custom ops for Qwen3."""

from __future__ import annotations

from typing import TYPE_CHECKING

from tiiny_craft import Tensor, add, component, gather, nn, program, sub

from .model import (
    CachePorts,
    Qwen3CraftConfig,
    Qwen3DecoderLayer,
    Qwen3Head,
    SharedPorts,
)


if TYPE_CHECKING:
    from tiiny_kernels.ops import KernelOp


def final_norm_op(config: Qwen3CraftConfig) -> KernelOp:
    from tiiny_kernels import kernel
    from tiiny_kernels import language as tl

    eps = config.rms_norm_eps

    @kernel
    def head_norm(hidden, weight):
        return tl.rms_norm(hidden, weight, eps=eps)

    return head_norm.specialize((1, 1, config.hidden_size))


class Qwen3AttendStage(nn.Model):
    def __init__(self, layer: Qwen3DecoderLayer) -> None:
        self.input_layernorm = layer.input_layernorm
        self.self_attn = layer.self_attn
        self.last_token = layer.last_token

    @component
    def forward(self, hidden: Tensor, ports: CachePorts[Tensor], shared: SharedPorts[Tensor]) -> Tensor:
        attended = add(hidden, self.self_attn.forward(self.input_layernorm(hidden), ports, shared))
        return gather(attended, sub(shared.current, 1), dim=1) if self.last_token else attended


class Qwen3FusedMlpStage(nn.Model):
    def __init__(self, layer: Qwen3DecoderLayer) -> None:
        self.post_attention_layernorm = layer.post_attention_layernorm
        self.mlp = layer.mlp

    @component
    def forward(self, attended: Tensor) -> Tensor:
        return add(attended, self.mlp.forward(self.post_attention_layernorm(attended)))


class Qwen3LastTokenStage(nn.Model):
    @component
    def forward(self, attended: Tensor, current: Tensor) -> Tensor:
        return gather(attended, sub(current, 1), dim=1)


class Qwen3HeadSplitModel(nn.Module):
    """Native decoder layers paired with a split head that exposes head.norm."""

    def __init__(
        self,
        config: Qwen3CraftConfig,
        *,
        sequence_length: int,
        context_length: int,
        attention_bits: int,
        ffn_bits: int,
        head_bits: int,
        attention_qkvp_bits: int,
    ) -> None:
        self.layers = nn.ModuleList(
            tuple(
                Qwen3DecoderLayer(
                    config,
                    sequence_length=sequence_length,
                    context_length=context_length,
                    attention_bits=attention_bits,
                    ffn_bits=ffn_bits,
                    attention_qkvp_bits=attention_qkvp_bits,
                    last_token=index == config.num_hidden_layers - 1,
                )
                for index in range(config.num_hidden_layers)
            ),
            checkpoint="model.layers",
        )
        self.head = Qwen3Head(config, bits=head_bits)

    @program
    def forward(
        self,
        hidden: Tensor,
        caches: tuple[CachePorts[Tensor], ...],
        shared: SharedPorts[Tensor],
    ) -> dict[str, Tensor]:
        for layer, cache in zip(self.layers, caches, strict=True):
            hidden = layer(hidden, cache, shared)
        return {"logits": self.head.project(hidden)}


class Qwen3LayeredKernelModel(nn.Module):
    """Per-layer attend/MLP split view for tiiny-kernels replacement."""

    def __init__(
        self,
        config: Qwen3CraftConfig,
        *,
        sequence_length: int,
        context_length: int,
        attention_bits: int,
        ffn_bits: int,
        head_bits: int,
        attention_qkvp_bits: int,
        split_head: bool = False,
    ) -> None:
        self.split_head = split_head
        layers = tuple(
            Qwen3DecoderLayer(
                config,
                sequence_length=sequence_length,
                context_length=context_length,
                attention_bits=attention_bits,
                ffn_bits=ffn_bits,
                attention_qkvp_bits=attention_qkvp_bits,
                last_token=index == config.num_hidden_layers - 1,
            )
            for index in range(config.num_hidden_layers)
        )
        self.layer_attend = nn.ModuleList(
            tuple(Qwen3AttendStage(layer) for layer in layers), checkpoint="model.layers"
        )
        self.layer_mlp = nn.ModuleList(
            tuple(Qwen3FusedMlpStage(layer) for layer in layers), checkpoint="model.layers"
        )
        self.head = Qwen3Head(config, bits=head_bits)

    @program
    def forward(
        self,
        hidden: Tensor,
        caches: tuple[CachePorts[Tensor], ...],
        shared: SharedPorts[Tensor],
    ) -> dict[str, Tensor]:
        for attend, mlp, cache in zip(self.layer_attend, self.layer_mlp, caches, strict=True):
            hidden = mlp(attend(hidden, cache, shared))
        logits = self.head.project(hidden) if self.split_head else self.head(hidden)
        return {"logits": logits}
