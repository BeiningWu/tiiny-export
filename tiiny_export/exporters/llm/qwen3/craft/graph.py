"""One Qwen3 craft graph: precision configuration and IR definition."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property

import tiiny_ir as tir

from tiiny_craft import ProgramDefinition, define
from tiiny_export.exporters.common.craft import (
    QuantPrecision,
    fused_attention_graph,
    kv_cache_ports,
    pack_layer_weights,
    replace_packed_component,
    shared_length_ports,
)
from tiiny_export.exporters.llm.qwen3.craft.kernel_graph import (
    Qwen3HeadSplitModel,
    Qwen3LastTokenStage,
    Qwen3LayeredKernelModel,
)
from tiiny_export.exporters.llm.qwen3.craft.model import (
    CachePorts,
    Qwen3CraftConfig,
    Qwen3Model,
    SharedPorts,
)


Qwen3Precision = QuantPrecision


@dataclass(frozen=True)
class Qwen3Graph:
    """One prefill/decode graph variant: bucket specs, precision, and IR definition."""

    config: Qwen3CraftConfig
    sequence_length: int
    context_length: int
    precision: Qwen3Precision
    head_norm: tir.ExternalStageV2 | None = None
    fused_mlp: tuple[tir.ExternalStageV2, object] | None = None
    fused_attn: tuple[tir.ExternalStageV2, object] | None = None
    fused_mlp_last: tuple[tir.ExternalStageV2, object] | None = None

    def __post_init__(self) -> None:
        if self.sequence_length < 1 or self.context_length < self.sequence_length:
            raise ValueError("require 1 <= sequence_length <= context_length")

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

    def build_program(self) -> tir.Program:
        return self.definition.program

    def weight_registry(self):
        return self.definition.weight_registry

    @cached_property
    def model(self) -> Qwen3Model | Qwen3HeadSplitModel | Qwen3LayeredKernelModel:
        kwargs = dict(
            sequence_length=self.sequence_length,
            context_length=self.context_length,
            attention_bits=self.precision.attention_weights,
            ffn_bits=self.precision.ffn_weights,
            head_bits=self.precision.head_weights,
            attention_qkvp_bits=self.precision.attention_qkvp,
        )
        if self.fused_mlp is not None or self.fused_attn is not None:
            return Qwen3LayeredKernelModel(self.config, split_head=self.head_norm is not None, **kwargs)
        if self.head_norm is not None:
            return Qwen3HeadSplitModel(self.config, **kwargs)
        return Qwen3Model(self.config, **kwargs)

    def _build_with_fused_attn(self) -> tuple[ProgramDefinition, tuple]:
        from tiiny_craft.nn.bindings import ModelBindings
        from tiiny_kernels.xh2.craft import bind_graph

        assert self.fused_attn is not None
        attn_stage, attn_op = self.fused_attn
        attn_spec = attn_op.spec()
        attn_layouts = dict(attn_op.weight_layouts)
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
        builder, layer_caches = fused_attention_graph(self.hidden_spec(), self.length_spec(), attn_spec, n_layers)
        h, valid, current = builder.inputs[:3]
        attn_ws = tuple(builder.buffer(s.spec()) for s in attn_spec.workspaces)
        mlp_ws = (
            tuple(builder.buffer(s.spec()) for s in self.fused_mlp[1].spec().workspaces)
            if self.fused_mlp is not None
            else None
        )
        mlp_last_ws = (
            tuple(builder.buffer(s.spec()) for s in self.fused_mlp_last[1].spec().workspaces)
            if self.fused_mlp_last is not None
            else None
        )
        cos_b = tir.ConstantBinding("model.rotary.cos", tir.TensorSpec((self.context_length, cfg.head_dim)))
        sin_b = tir.ConstantBinding("model.rotary.sin", tir.TensorSpec((self.context_length, cfg.head_dim)))
        last_token_stage = None
        if self.sequence_length > 1:
            last_token_stage = ModelBindings().bind_component(Qwen3LastTokenStage())

        packed: list = []
        for idx in range(n_layers):
            attend_comp = stages_by_name[f"layer_attend.{idx}"]
            row = attend_comp.constants.rows[0]
            dense = {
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
            attn_wb, attn_pw = pack_layer_weights(
                base.weight_registry,
                spec=attn_spec,
                weight_layouts=attn_layouts,
                sources={
                    r: (f"layer_attend.{idx}.self_attn.{r}.weight",) for r in ("q_proj", "k_proj", "v_proj", "o_proj")
                },
                layer_indices=(idx,),
            )
            packed.extend(attn_pw)
            h = bind_graph(builder, attn_stage, weights={**attn_wb, **dense}, workspaces=attn_ws)(
                h, *layer_caches[idx], valid, current
            )
            is_last = idx == n_layers - 1 and self.sequence_length > 1
            if is_last:
                h = builder.call(last_token_stage, h, current)
            mlp_pair = self.fused_mlp_last if is_last else self.fused_mlp
            mlp_ws_use = mlp_last_ws if is_last else mlp_ws
            if mlp_pair is not None:
                m_stage, m_op = mlp_pair
                m_comp = stages_by_name[f"layer_mlp.{idx}"]
                m_row = m_comp.constants.rows[0]
                norm_b = next(b for b in m_row if b.key.endswith(".post_attention_layernorm.weight"))
                m_wb, m_pw = pack_layer_weights(
                    base.weight_registry,
                    spec=m_op.spec(),
                    weight_layouts=dict(m_op.weight_layouts),
                    sources={
                        "gate": (f"layer_mlp.{idx}.mlp.gate_proj.weight",),
                        "up": (f"layer_mlp.{idx}.mlp.up_proj.weight",),
                        "down": (f"layer_mlp.{idx}.mlp.down_proj.weight",),
                    },
                    layer_indices=(idx,),
                )
                packed.extend(m_pw)
                m_extra = {"norm_weight": tir.ConstantBinding(norm_b.key, tir.TensorSpec((cfg.hidden_size,)))}
                h = bind_graph(builder, m_stage, weights={**m_wb, **m_extra}, workspaces=mlp_ws_use)(h)
            else:
                h = builder.call(stages_by_name[f"layer_mlp.{idx}"], h)

        if self.head_norm is not None:
            norm_b = tir.ConstantBinding("head.norm.weight", tir.TensorSpec((cfg.hidden_size,)))
            h = bind_graph(builder, self.head_norm, weights={"weight": norm_b})(h)
            logits = builder.call(stages_by_name["head.lm_head"], h)
        else:
            logits = builder.call(stages_by_name["head"], h)
        return replace(base, program=builder.build({"logits": logits})), tuple(packed)

    @cached_property
    def _built(self) -> tuple[ProgramDefinition, tuple]:
        if self.fused_attn is not None:
            return self._build_with_fused_attn()
        definition = define(
            self.model,
            self.hidden_spec(),
            tuple(self.layer_ports() for _ in range(self.config.num_hidden_layers)),
            self.shared_ports(),
        )
        packed: list = []
        program = definition.program
        if self.head_norm is not None:
            from tiiny_kernels import replace_component

            row = tir.TensorSpec((1, 1, self.config.hidden_size))
            if (
                not isinstance(self.head_norm, tir.ExternalStageV2)
                or self.head_norm.inputs[: self.head_norm.data_count] != (row,)
                or self.head_norm.outputs != (row,)
            ):
                raise ValueError("Qwen3 head_norm must normalize a single gathered row through a V2 stage")
            program = replace_component(program, "head.norm", self.head_norm, weights={"weight": "head.norm.weight"})
            definition = replace(definition, program=program)
        if self.fused_mlp is not None:
            for idx in range(self.config.num_hidden_layers):
                is_last = idx == self.config.num_hidden_layers - 1 and self.sequence_length > 1
                pair = self.fused_mlp_last if is_last else self.fused_mlp
                if pair is None:
                    continue
                stage, op = pair
                spec = op.spec()
                layouts = dict(op.weight_layouts)
                comp = f"layer_mlp.{idx}"
                matches = [f for f in definition.program.following if f.name == comp]
                if len(matches) != 1 or matches[0].constants is None:
                    raise ValueError(f"expected single stateless MLP component {comp!r}")
                norm_row = matches[0].constants.rows[0]
                norm_b = next(b for b in norm_row if b.key.endswith(".post_attention_layernorm.weight"))
                extra = {"norm_weight": tir.ConstantBinding(norm_b.key, tir.TensorSpec((self.config.hidden_size,)))}
                definition, pw = replace_packed_component(
                    definition,
                    comp,
                    stage,
                    spec=spec,
                    weight_layouts=layouts,
                    sources={
                        "gate": (f"{comp}.mlp.gate_proj.weight",),
                        "up": (f"{comp}.mlp.up_proj.weight",),
                        "down": (f"{comp}.mlp.down_proj.weight",),
                    },
                    extra_bindings=extra,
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
