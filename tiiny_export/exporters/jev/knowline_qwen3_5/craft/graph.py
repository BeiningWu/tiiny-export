"""KnowLine hybrid attention prefill graph with last-token logits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import tiiny_ir as tir

from tiiny_craft import nn
from tiiny_craft.weights.registry import BindingRegistry
from tiiny_export.exporters.common.craft import CachePorts, QuantPrecision, kv_cache_ports

from .model import (
    GDNCachePorts,
    KnowLineCraftConfig,
    KnowLineFullLayer,
    KnowLineHead,
    KnowLineLinearLayer,
    KnowLineRope,
)
from .specs import PREFILL_LENGTH
from .weights import register_constants


@dataclass(frozen=True)
class KnowLinePrecision(QuantPrecision):
    cache_hmfp: bool = True

    @classmethod
    def from_quant(
        cls, *, int8: bool, quant_groups: dict[str, Any] | None, cache_hmfp: bool = True
    ) -> KnowLinePrecision:
        return super().from_quant(int8=int8, quant_groups=quant_groups, cache_hmfp=cache_hmfp)


@dataclass(frozen=True)
class KnowLineBuild:
    program: tir.Program
    registry: BindingRegistry


@dataclass(frozen=True)
class KnowLineGraph:
    config: KnowLineCraftConfig
    sequence_length: int
    context_length: int
    precision: KnowLinePrecision

    def __post_init__(self) -> None:
        if self.sequence_length != PREFILL_LENGTH or self.context_length < PREFILL_LENGTH:
            raise ValueError(f"KnowLine requires {PREFILL_LENGTH}-token prefill and at least that much context")

    @property
    def linear_indices(self) -> tuple[int, ...]:
        return tuple(i for i, kind in enumerate(self.config.layer_types) if kind == "linear_attention")

    def hidden_spec(self) -> tir.TensorSpec:
        return tir.TensorSpec((1, self.sequence_length, self.config.hidden_size))

    def length_spec(self) -> tir.TensorSpec:
        return tir.TensorSpec((1,), "int32")

    def position_spec(self) -> tir.TensorSpec:
        return tir.TensorSpec((self.sequence_length,), "int32")

    def mask_spec(self) -> tir.TensorSpec:
        return tir.TensorSpec((1, self.sequence_length), "float16")

    def full_cache_spec(self) -> tir.TensorSpec:
        return tir.TensorSpec((1, self.config.num_key_value_heads, self.context_length, self.config.head_dim))

    def linear_cache_specs(self) -> GDNCachePorts[tir.TensorSpec]:
        config = self.config
        conv_dim = (
            2 * config.linear_num_key_heads * config.linear_key_head_dim
            + config.linear_num_value_heads * config.linear_value_head_dim
        )
        return GDNCachePorts(
            tir.TensorSpec((1, conv_dim, config.linear_conv_kernel_dim)),
            tir.TensorSpec(
                (
                    1,
                    config.linear_num_value_heads,
                    config.linear_key_head_dim,
                    config.linear_value_head_dim,
                )
            ),
        )

    def full_ports(self) -> CachePorts[tir.TensorSpec]:
        return kv_cache_ports(self.full_cache_spec().shape, cache_hmfp=self.precision.cache_hmfp)

    def logits_spec(self) -> tir.TensorSpec:
        return tir.TensorSpec((1, 1, self.config.vocab_size))

    def build(self) -> KnowLineBuild:
        bindings = nn.ModelBindings()
        program = self._build_program(bindings)
        register_constants(self, bindings.registry)
        return KnowLineBuild(program, bindings.finish())

    def _build_program(self, bindings: nn.ModelBindings) -> tir.Program:
        config = self.config
        s = self.sequence_length
        rope = KnowLineRope(
            context_length=self.context_length,
            rotary_dim=config.rotary_dim,
            sequence_length=s,
        )
        rope_stage = tir.stage(rope.as_block())

        stages: list[tir.Stage] = []
        for index, kind in enumerate(config.layer_types):
            if kind == "linear_attention":
                layer = KnowLineLinearLayer(
                    config,
                    sequence_length=s,
                    bits=self.precision.attention_weights,
                    ffn_bits=self.precision.ffn_weights,
                )
                stage = bindings.bind_model(
                    layer,
                    prefix="model.language_model.layers",
                    indices=(index,),
                    layer_ports=self.linear_cache_specs(),
                )
            else:
                layer = KnowLineFullLayer(
                    config,
                    sequence_length=s,
                    bits=self.precision.attention_weights,
                    ffn_bits=self.precision.ffn_weights,
                    qkvp_bits=self.precision.attention_qkvp,
                )
                stage = bindings.bind_model(
                    layer,
                    prefix="model.language_model.layers",
                    indices=(index,),
                    layer_ports=self.full_ports(),
                )
            stages.append(stage)

        head_stage = bindings.bind_model(KnowLineHead(config, bits=self.precision.head_weights))
        builder = tir.GraphBuilder(
            {
                "hidden": self.hidden_spec(),
                "time_position_ids": self.position_spec(),
                "height_position_ids": self.position_spec(),
                "width_position_ids": self.position_spec(),
                "valid": self.length_spec(),
                "current": self.length_spec(),
                "linear_mask": self.mask_spec(),
            }
        )
        h, t_ids, h_ids, w_ids, valid_h, current_h, mask_h = builder.inputs
        cos, sin = builder.call(rope_stage, t_ids, h_ids, w_ids, outputs=2)
        conv_outputs: list[tir.TensorHandle] = []
        for kind, stage in zip(config.layer_types, stages, strict=True):
            if kind == "linear_attention":
                h, conv = builder.call(stage, h, mask_h, current_h, outputs=2)
                conv_outputs.append(conv)
            else:
                h = builder.call(stage, h, valid_h, current_h, cos, sin, outputs=1)

        outputs = {"logits": builder.call(head_stage, h, current_h, outputs=1)}
        for index, value in zip(self.linear_indices, conv_outputs, strict=True):
            outputs[f"conv_{index}"] = value
        return builder.build(outputs)
