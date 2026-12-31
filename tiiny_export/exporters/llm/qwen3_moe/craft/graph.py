"""One Qwen3-MoE craft graph: precision configuration and IR definition."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property
from typing import Any

import tiiny_ir as tir

from tiiny_craft import ProgramDefinition, define
from tiiny_export.core.quantization import resolve_quant_bits
from tiiny_export.exporters.common.craft import (
    fused_attention_graph,
    kv_cache_ports,
    pack_layer_weights,
    replace_packed_component,
    shared_length_ports,
)
from tiiny_export.exporters.llm.qwen3_moe.craft.kernel_graph import (
    Qwen3MoeFinalRouteStage,
    Qwen3MoeKernelModel,
)
from tiiny_export.exporters.llm.qwen3_moe.craft.model import (
    CachePorts,
    Qwen3MoeCraftConfig,
    Qwen3MoeModel,
    SharedPorts,
)


@dataclass(frozen=True)
class Qwen3MoePrecision:
    attention_weights: int
    moe_weights: int
    head_weights: int
    attention_qkvp: int = 8
    cache_hmfp: bool = False

    def __post_init__(self) -> None:
        for name in ("attention_weights", "moe_weights", "head_weights"):
            if type(getattr(self, name)) is not int or getattr(self, name) not in (4, 5, 6, 7, 8):
                raise ValueError(f"{name} must be an integer from 4 through 8")
        if self.attention_qkvp not in (8, 16):
            raise ValueError("attention_qkvp must be 8 or 16")
        if type(self.cache_hmfp) is not bool:
            raise ValueError("cache_hmfp must be bool")

    @classmethod
    def from_quant(
        cls, *, int8: bool, quant_groups: dict[str, Any] | None, cache_hmfp: bool = False
    ) -> Qwen3MoePrecision:
        bits = resolve_quant_bits(int8=int8, quant_groups=quant_groups, moe=True)
        return cls(
            attention_weights=bits["attention"],
            moe_weights=bits["moe"],
            head_weights=bits["base"],
            cache_hmfp=cache_hmfp,
        )


@dataclass(frozen=True)
class Qwen3MoeGraph:
    """One prefill/decode graph variant: bucket specs, precision, and IR definition."""

    config: Qwen3MoeCraftConfig
    sequence_length: int
    context_length: int
    precision: Qwen3MoePrecision
    routed_moe: tuple[tir.ExternalStageV2, object] | None = None
    fused_attn_rt: tuple[tir.ExternalStageV2, object] | None = None
    fused_attn_plain: tuple[tir.ExternalStageV2, object] | None = None
    routed_moe_last: tuple[tir.ExternalStageV2, object] | None = None

    def __post_init__(self) -> None:
        if self.sequence_length < 1 or self.context_length < self.sequence_length:
            raise ValueError("require 1 <= sequence_length <= context_length")
        if self.routed_moe is not None and not self.routed_moe[1].problem.add_residual:
            raise ValueError("Qwen3-MoE routed_moe requires add_residual=True")
        if self.routed_moe_last is not None and not self.routed_moe_last[1].problem.add_residual:
            raise ValueError("Qwen3-MoE routed_moe_last requires add_residual=True")

    def hidden_spec(self) -> tir.TensorSpec:
        return tir.TensorSpec((1, self.sequence_length, self.config.hidden_size))

    def cache_spec(self) -> tir.TensorSpec:
        return tir.TensorSpec((1, self.config.num_key_value_heads, self.context_length, self.config.head_dim))

    def length_spec(self) -> tir.TensorSpec:
        return tir.TensorSpec((1,), "int32")

    def layer_ports(self) -> CachePorts[tir.TensorSpec]:
        return kv_cache_ports(self.cache_spec().shape, cache_hmfp=self.precision.cache_hmfp)

    def shared_ports(self) -> SharedPorts[tir.TensorSpec]:
        return shared_length_ports()

    def weight_registry(self):
        return self.definition.weight_registry

    def build_program(self) -> tir.Program:
        return self.definition.program

    @cached_property
    def model(self) -> Qwen3MoeModel | Qwen3MoeKernelModel:
        kwargs = dict(
            sequence_length=self.sequence_length,
            context_length=self.context_length,
            attention_bits=self.precision.attention_weights,
            moe_bits=self.precision.moe_weights,
            head_bits=self.precision.head_weights,
            attention_qkvp_bits=self.precision.attention_qkvp,
        )
        if self.routed_moe is not None or self.fused_attn_rt is not None:
            return Qwen3MoeKernelModel(self.config, **kwargs)
        return Qwen3MoeModel(self.config, **kwargs)

    def _build_with_fused_attn(self) -> tuple[ProgramDefinition, tuple]:
        from tiiny_craft.nn.bindings import ModelBindings
        from tiiny_kernels.xh2.craft import bind_graph

        assert self.fused_attn_rt is not None
        assert self.routed_moe is not None
        rt_stage, rt_op = self.fused_attn_rt
        moe_stage, moe_op = self.routed_moe
        cfg = self.config
        n_layers = cfg.num_hidden_layers
        base = define(
            self.model,
            self.hidden_spec(),
            tuple(self.layer_ports() for _ in range(n_layers)),
            self.shared_ports(),
            coalesce_loops=False,
        )
        stages_by_name = {s.name: s for s in base.program.following if s.name}
        rt_spec = rt_op.spec()
        rt_layouts = dict(rt_op.weight_layouts)
        builder, layer_caches = fused_attention_graph(self.hidden_spec(), self.length_spec(), rt_spec, n_layers)
        h, valid, current = builder.inputs[:3]
        rt_ws = tuple(builder.buffer(s.spec()) for s in rt_spec.workspaces)
        moe_ws = tuple(builder.buffer(s.spec()) for s in moe_op.spec().workspaces)
        plain_ws = (
            tuple(builder.buffer(s.spec()) for s in self.fused_attn_plain[1].spec().workspaces)
            if self.fused_attn_plain is not None
            else None
        )
        moe_last_ws = (
            tuple(builder.buffer(s.spec()) for s in self.routed_moe_last[1].spec().workspaces)
            if self.routed_moe_last is not None
            else None
        )
        cos_b = tir.ConstantBinding("model.rotary.cos", tir.TensorSpec((self.context_length, cfg.head_dim)))
        sin_b = tir.ConstantBinding("model.rotary.sin", tir.TensorSpec((self.context_length, cfg.head_dim)))

        packed: list = []
        for idx in range(n_layers):
            attend_comp = stages_by_name[f"layer_attend.{idx}"]
            row = attend_comp.constants.rows[0]
            dense_base = {
                "input_norm": tir.ConstantBinding(
                    next(b.key for b in row if b.key.endswith(".input_layernorm.weight")),
                    tir.TensorSpec((cfg.hidden_size,)),
                ),
                "q_norm": tir.ConstantBinding(
                    next(b.key for b in row if b.key.endswith(".self_attn.q_norm.weight")),
                    tir.TensorSpec((cfg.head_dim,)),
                ),
                "k_norm": tir.ConstantBinding(
                    next(b.key for b in row if b.key.endswith(".self_attn.k_norm.weight")),
                    tir.TensorSpec((cfg.head_dim,)),
                ),
                "cos_table": cos_b,
                "sin_table": sin_b,
            }
            is_last = idx == n_layers - 1 and self.sequence_length > 1
            if is_last:
                assert self.fused_attn_plain is not None and self.routed_moe_last is not None
                pl_stage, pl_op = self.fused_attn_plain
                ml_stage, ml_op = self.routed_moe_last
                pl_wb, pl_pw = pack_layer_weights(
                    base.weight_registry,
                    spec=pl_op.spec(),
                    weight_layouts=dict(pl_op.weight_layouts),
                    sources={
                        r: (f"layer_attend.{idx}.self_attn.{r}.weight",)
                        for r in ("q_proj", "k_proj", "v_proj", "o_proj")
                    },
                    layer_indices=(idx,),
                )
                packed.extend(pl_pw)
                attended = bind_graph(builder, pl_stage, weights={**pl_wb, **dense_base}, workspaces=plain_ws)(
                    h, *layer_caches[idx], valid, current
                )
                from tiiny_export.exporters.llm.qwen3_moe.craft.model import Qwen3MoeDecoderLayer

                dummy_layer = Qwen3MoeDecoderLayer(
                    cfg,
                    sequence_length=1,
                    context_length=self.context_length,
                    attention_bits=self.precision.attention_weights,
                    moe_bits=self.precision.moe_weights,
                    attention_qkvp_bits=self.precision.attention_qkvp,
                )
                route_stage = ModelBindings().bind_component(
                    Qwen3MoeFinalRouteStage(dummy_layer),
                    prefix=f"model.layers.{idx}",
                    logical_prefix=f"layer_attend.{idx}",
                )
                att_1, norm_1, probs_1 = builder.call(route_stage, attended, current, outputs=3)
                ml_wb, ml_pw = pack_layer_weights(
                    base.weight_registry,
                    spec=ml_op.spec(),
                    weight_layouts=dict(ml_op.weight_layouts),
                    sources={
                        "gate": (f"layer_experts.{idx}.experts.gate.weight",),
                        "up": (f"layer_experts.{idx}.experts.up.weight",),
                        "down": (f"layer_experts.{idx}.experts.down.weight",),
                    },
                    layer_indices=(idx,),
                )
                packed.extend(ml_pw)
                h = bind_graph(builder, ml_stage, weights=ml_wb, workspaces=moe_last_ws)(norm_1, probs_1, att_1)
            else:
                dense_rt = {
                    **dense_base,
                    "post_norm": tir.ConstantBinding(
                        next(b.key for b in row if b.key.endswith(".post_attention_layernorm.weight")),
                        tir.TensorSpec((cfg.hidden_size,)),
                    ),
                }
                rt_wb, rt_pw = pack_layer_weights(
                    base.weight_registry,
                    spec=rt_spec,
                    weight_layouts=rt_layouts,
                    sources={
                        **{
                            r: (f"layer_attend.{idx}.self_attn.{r}.weight",)
                            for r in ("q_proj", "k_proj", "v_proj", "o_proj")
                        },
                        "router_proj": (f"layer_attend.{idx}.gate.weight",),
                    },
                    layer_indices=(idx,),
                )
                packed.extend(rt_pw)
                attended, norm, probs = bind_graph(builder, rt_stage, weights={**rt_wb, **dense_rt}, workspaces=rt_ws)(
                    h, *layer_caches[idx], valid, current
                )
                moe_wb, moe_pw = pack_layer_weights(
                    base.weight_registry,
                    spec=moe_op.spec(),
                    weight_layouts=dict(moe_op.weight_layouts),
                    sources={
                        "gate": (f"layer_experts.{idx}.experts.gate.weight",),
                        "up": (f"layer_experts.{idx}.experts.up.weight",),
                        "down": (f"layer_experts.{idx}.experts.down.weight",),
                    },
                    layer_indices=(idx,),
                )
                packed.extend(moe_pw)
                h = bind_graph(builder, moe_stage, weights=moe_wb, workspaces=moe_ws)(norm, probs, attended)

        logits = builder.call(stages_by_name["head"], h)
        return replace(base, program=builder.build({"logits": logits})), tuple(packed)

    @cached_property
    def _built(self) -> tuple[ProgramDefinition, tuple]:
        if self.fused_attn_rt is not None:
            return self._build_with_fused_attn()
        definition = define(
            self.model,
            self.hidden_spec(),
            tuple(self.layer_ports() for _ in range(self.config.num_hidden_layers)),
            self.shared_ports(),
        )
        if self.routed_moe is None:
            return definition, ()
        packed: list = []
        for idx in range(self.config.num_hidden_layers):
            is_last = idx == self.config.num_hidden_layers - 1 and self.sequence_length > 1
            pair = self.routed_moe_last if is_last else self.routed_moe
            if pair is None:
                continue
            stage, op = pair
            spec = op.spec()
            layouts = dict(op.weight_layouts)
            comp = f"layer_experts.{idx}"
            definition, pw = replace_packed_component(
                definition,
                comp,
                stage,
                spec=spec,
                weight_layouts=layouts,
                sources={
                    "gate": (f"{comp}.experts.gate.weight",),
                    "up": (f"{comp}.experts.up.weight",),
                    "down": (f"{comp}.experts.down.weight",),
                },
                layer_indices=(idx,),
            )
            packed.extend(pw)
        return definition, tuple(packed)

    @cached_property
    def definition(self) -> ProgramDefinition:
        return self._built[0]

    @cached_property
    def packed_weights(self) -> tuple:
        return self._built[1]
