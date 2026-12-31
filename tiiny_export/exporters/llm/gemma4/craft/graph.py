"""Gemma4 four-input graph ABI and heterogeneous cache declarations."""

from dataclasses import asdict, dataclass, replace
from functools import cached_property

import tiiny_ir as tir

from tiiny_craft import ProgramDefinition, define
from tiiny_export.core.quantization import resolve_quant_bits
from tiiny_export.exporters.common.craft import fused_attention_graph, pack_layer_weights, replace_packed_component

from .kernel_graph import Gemma4HeadDirect, Gemma4KernelModel, Gemma4PostAttnRouteStage
from .model import CachePorts, Gemma4CraftConfig, Gemma4Model, SharedPorts


@dataclass(frozen=True)
class Gemma4Precision:
    attention_weights: int = 4
    ffn_weights: int = 4
    moe_weights: int = 4
    head_weights: int = 4
    attention_qkvp: int = 8
    cache_hmfp: bool = True

    @classmethod
    def from_quant(cls, *, int8, quant_groups, cache_hmfp=True):
        groups = quant_groups or {}
        if unknown := set(groups) - {"attention", "ffn", "moe"}:
            raise ValueError(f"unsupported Gemma4 quant groups: {sorted(unknown)}")
        dense = resolve_quant_bits(int8=int8, quant_groups={k: v for k, v in groups.items() if k != "moe"}, moe=False)
        sparse = resolve_quant_bits(int8=int8, quant_groups={k: v for k, v in groups.items() if k != "ffn"}, moe=True)
        return cls(dense["attention"], dense["ffn"], sparse["moe"], dense["base"], cache_hmfp=cache_hmfp)

    def __post_init__(self):
        if any(
            type(bits) is not int or bits not in (4, 5, 6, 7, 8)
            for bits in (self.attention_weights, self.ffn_weights, self.moe_weights, self.head_weights)
        ):
            raise ValueError("weight bits must be integers from 4 through 8")
        if self.attention_qkvp not in (8, 16) or type(self.cache_hmfp) is not bool:
            raise ValueError("attention_qkvp must be 8/16 and cache_hmfp bool")

    def to_manifest(self):
        return asdict(self)


@dataclass(frozen=True)
class Gemma4Graph:
    config: Gemma4CraftConfig
    sequence_length: int
    context_length: int
    precision: Gemma4Precision
    routed_moe: tuple[tir.ExternalStageV2, object] | None = None
    dense_mlp: tuple[tir.ExternalStageV2, object] | None = None
    fused_attn: tuple[tir.ExternalStageV2, object] | None = None

    def __post_init__(self):
        self.config.validate(context_length=self.context_length, sequence_lengths=(self.sequence_length,))
        if (
            self.routed_moe is not None or self.dense_mlp is not None or self.fused_attn is not None
        ) and not self.config.enable_moe_block:
            raise ValueError("Gemma4 tiiny-kernels replacement requires an MoE model config")
        if self.routed_moe is not None and not self.routed_moe[1].problem.gemma4_post_moe:
            raise ValueError("Gemma4 routed_moe requires gemma4_post_moe=True")
        if self.dense_mlp is not None:
            prob = self.dense_mlp[1].problem
            if not (prob.fuse_norm and prob.post_norm and not prob.add_residual):
                raise ValueError("Gemma4 dense_mlp requires fuse_norm=True, post_norm=True, and add_residual=False")
        if self.fused_attn is not None and self.routed_moe is None:
            raise ValueError("Gemma4 fused_attn requires routed_moe with gemma4_post_moe=True")

    def hidden_spec(self):
        return tir.TensorSpec((1, self.sequence_length, self.config.hidden_size))

    def layer_ports(self, index):
        layer = self.config.layers[index]
        shape = (1, layer.num_key_value_heads, self.context_length, layer.head_dim)
        if self.precision.cache_hmfp and layer.kind == "full_attention":
            return CachePorts(tir.CacheSpec(shape, role="k"), tir.CacheSpec(shape, role="v"))
        return CachePorts(tir.TensorSpec(shape), tir.TensorSpec(shape))

    def shared_ports(self):
        length = (self.config.sliding_window + self.sequence_length - 1 + 15) // 16 * 16
        return SharedPorts(
            tir.TensorSpec((1,), "int32"),
            tir.TensorSpec((1,), "int32"),
            tir.TensorSpec((1, 1, self.sequence_length, length)),
        )

    @cached_property
    def model(self) -> Gemma4Model | Gemma4KernelModel:
        kwargs = dict(
            sequence_length=self.sequence_length,
            context_length=self.context_length,
            precision=self.precision,
        )
        if self.routed_moe is not None or self.dense_mlp is not None or self.fused_attn is not None:
            return Gemma4KernelModel(self.config, **kwargs)
        return Gemma4Model(self.config, **kwargs)

    def _moe_extra_bindings(self, comp, *, cap: int) -> dict:
        scale_rows = []
        pn2_rows = []
        pn_rows = []
        ls_rows = []
        for row in comp.constants.rows:
            scale_rows.append(
                tir.ConstantBinding(
                    next(b.key for b in row if b.key.endswith(".experts.scale")),
                    tir.TensorSpec((self.config.num_experts,)),
                )
            )
            pn2_rows.append(
                tir.ConstantBinding(
                    next(b.key for b in row if b.key.endswith(".post_feedforward_layernorm_2.weight")),
                    tir.TensorSpec((self.config.hidden_size,)),
                )
            )
            pn_rows.append(
                tir.ConstantBinding(
                    next(b.key for b in row if b.key.endswith(".post_feedforward_layernorm.weight")),
                    tir.TensorSpec((self.config.hidden_size,)),
                )
            )
            ls_rows.append(
                tir.ConstantBinding(
                    next(b.key for b in row if b.key.endswith(".layer_scalar")),
                    tir.TensorSpec((128,)),
                )
            )
        return {
            "expert_scale": scale_rows[0] if cap == 1 else tir.LayerBinding(tuple(scale_rows)),
            "post_norm2_weight": pn2_rows[0] if cap == 1 else tir.LayerBinding(tuple(pn2_rows)),
            "post_norm_weight": pn_rows[0] if cap == 1 else tir.LayerBinding(tuple(pn_rows)),
            "layer_scalar": ls_rows[0] if cap == 1 else tir.LayerBinding(tuple(ls_rows)),
        }

    def _mlp_extra_bindings(self, comp, *, cap: int, op) -> dict:
        extra = {}
        if op.problem.fuse_norm:
            in_rows = [
                tir.ConstantBinding(
                    next(b.key for b in row if b.key.endswith(".pre_feedforward_layernorm.weight")),
                    tir.TensorSpec((self.config.hidden_size,)),
                )
                for row in comp.constants.rows
            ]
            extra["norm_weight"] = in_rows[0] if cap == 1 else tir.LayerBinding(tuple(in_rows))
        if op.problem.post_norm:
            out_rows = [
                tir.ConstantBinding(
                    next(b.key for b in row if b.key.endswith(".post_feedforward_layernorm_1.weight")),
                    tir.TensorSpec((self.config.hidden_size,)),
                )
                for row in comp.constants.rows
            ]
            extra["post_norm_weight"] = out_rows[0] if cap == 1 else tir.LayerBinding(tuple(out_rows))
        return extra

    def _build_with_fused_attn(self) -> tuple[ProgramDefinition, tuple]:
        from tiiny_craft.nn.bindings import ModelBindings
        from tiiny_kernels.xh2.craft import bind_graph

        assert self.fused_attn is not None and self.routed_moe is not None
        cfg = self.config
        if not all(layer.kind == "sliding_attention" for layer in cfg.layers):
            raise ValueError("Gemma4 fused_attn graph path requires all layers to be sliding_attention")
        attn_stage, attn_op = self.fused_attn
        moe_stage, moe_op = self.routed_moe
        attn_spec = attn_op.spec()
        n_layers = cfg.num_hidden_layers
        base = define(
            self.model,
            self.hidden_spec(),
            tuple(self.layer_ports(i) for i in range(n_layers)),
            self.shared_ports(),
            coalesce_loops=False,
        )
        stages_by_name = {s.name: s for s in base.program.following if s.name}
        shared = self.shared_ports()
        builder, layer_caches = fused_attention_graph(
            self.hidden_spec(), shared.valid, attn_spec, n_layers, mask=shared.attention_mask
        )
        h, valid, current, mask = builder.inputs[:4]
        attn_ws = tuple(builder.buffer(s.spec()) for s in attn_spec.workspaces)
        moe_ws = tuple(builder.buffer(s.spec()) for s in moe_op.spec().workspaces)
        mlp_ws = (
            tuple(builder.buffer(s.spec()) for s in self.dense_mlp[1].spec().workspaces)
            if self.dense_mlp is not None
            else None
        )
        packed: list = []
        for idx in range(n_layers):
            layer = cfg.layers[idx]
            pre_comp = stages_by_name[f"layer_attn_norm.{idx}"]
            row = pre_comp.constants.rows[0]
            cos_name = f"gemma4.rotary.{layer.kind}.{layer.head_dim}.cos"
            sin_name = f"gemma4.rotary.{layer.kind}.{layer.head_dim}.sin"
            dense_attn = {
                "input_norm": tir.ConstantBinding(
                    next(b.key for b in row if b.key.endswith(".input_layernorm.weight")),
                    tir.TensorSpec((cfg.hidden_size,)),
                ),
                "q_norm": tir.ConstantBinding(
                    next(b.key for b in row if b.key.endswith(".self_attn.q_norm.weight")),
                    tir.TensorSpec((layer.head_dim,)),
                ),
                "k_norm": tir.ConstantBinding(
                    next(b.key for b in row if b.key.endswith(".self_attn.k_norm.weight")),
                    tir.TensorSpec((layer.head_dim,)),
                ),
                "post_attn_norm": tir.ConstantBinding(
                    next(b.key for b in row if b.key.endswith(".post_attention_layernorm.weight")),
                    tir.TensorSpec((cfg.hidden_size,)),
                ),
                "cos_table": tir.ConstantBinding(cos_name, tir.TensorSpec((self.context_length, layer.head_dim))),
                "sin_table": tir.ConstantBinding(sin_name, tir.TensorSpec((self.context_length, layer.head_dim))),
            }
            g4_router = bool(attn_op.problem.fuse_gemma4_router)
            sources = {
                r: (f"layer_attn_norm.{idx}.self_attn.{r}.weight",) for r in ("q_proj", "k_proj", "v_proj", "o_proj")
            }
            if g4_router:
                dense_attn["pre_ffn2_norm"] = tir.ConstantBinding(
                    next(b.key for b in row if b.key.endswith(".pre_feedforward_layernorm_2.weight")),
                    tir.TensorSpec((cfg.hidden_size,)),
                )
                dense_attn["router_scale"] = tir.ConstantBinding(
                    next(b.key for b in row if b.key.endswith(".router.scale")),
                    tir.TensorSpec((cfg.hidden_size,)),
                )
                sources["router_proj"] = (f"layer_attn_norm.{idx}.router.proj.weight",)
            attn_wb, attn_pw = pack_layer_weights(
                base.weight_registry,
                spec=attn_spec,
                weight_layouts=dict(attn_op.weight_layouts),
                sources=sources,
                layer_indices=(idx,),
            )
            packed.extend(attn_pw)
            k_i, v_i = layer_caches[idx]
            if g4_router:
                attended, moe_hidden, probs = bind_graph(
                    builder, attn_stage, weights={**attn_wb, **dense_attn}, workspaces=attn_ws
                )(h, k_i, v_i, valid, current, mask)
            else:
                attended = bind_graph(builder, attn_stage, weights={**attn_wb, **dense_attn}, workspaces=attn_ws)(
                    h, k_i, v_i, valid, current, mask
                )
                from .model import Gemma4DecoderLayer

                dummy_layer = Gemma4DecoderLayer(
                    cfg,
                    idx,
                    sequence_length=self.sequence_length,
                    context_length=self.context_length,
                    precision=self.precision,
                )
                route_stage = ModelBindings().bind_component(
                    Gemma4PostAttnRouteStage(dummy_layer),
                    prefix=f"{cfg.checkpoint_prefix}.layers.{idx}",
                    logical_prefix=f"layer_attn_norm.{idx}",
                )
                moe_hidden, probs = builder.call(route_stage, attended, outputs=2)
            if self.dense_mlp is not None:
                m_stage, m_op = self.dense_mlp
                m_comp = stages_by_name[f"layer_dense_mlp.{idx}"]
                m_wb, m_pw = pack_layer_weights(
                    base.weight_registry,
                    spec=m_op.spec(),
                    weight_layouts=dict(m_op.weight_layouts),
                    sources={
                        "gate": (f"layer_dense_mlp.{idx}.mlp.gate_proj.weight",),
                        "up": (f"layer_dense_mlp.{idx}.mlp.up_proj.weight",),
                        "down": (f"layer_dense_mlp.{idx}.mlp.down_proj.weight",),
                    },
                    layer_indices=(idx,),
                )
                packed.extend(m_pw)
                m_extra = self._mlp_extra_bindings(m_comp, cap=1, op=m_op)
                dense = bind_graph(builder, m_stage, weights={**m_wb, **m_extra}, workspaces=mlp_ws)(attended)
            else:
                dense = builder.call(stages_by_name[f"layer_dense_mlp.{idx}"], attended)
            moe_comp = stages_by_name[f"layer_experts.{idx}"]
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
            moe_extra = self._moe_extra_bindings(moe_comp, cap=1)
            h = bind_graph(builder, moe_stage, weights={**moe_wb, **moe_extra}, workspaces=moe_ws)(
                moe_hidden, probs, attended, dense
            )
        head_stage = ModelBindings().bind_component(
            Gemma4HeadDirect(cfg, bits=self.precision.head_weights),
            prefix="",
            logical_prefix="head",
        )
        logits = builder.call(head_stage, h, current)
        return replace(base, program=builder.build({"logits": logits})), tuple(packed)

    @cached_property
    def _built(self) -> tuple[ProgramDefinition, tuple]:
        if self.fused_attn is not None:
            return self._build_with_fused_attn()
        definition = define(
            self.model,
            self.hidden_spec(),
            tuple(self.layer_ports(i) for i in range(self.config.num_hidden_layers)),
            self.shared_ports(),
        )
        packed: list = []
        if self.dense_mlp is not None:
            m_stage, m_op = self.dense_mlp
            m_spec = m_op.spec()
            m_layouts = dict(m_op.weight_layouts)
            mlp_comps = [f for f in definition.program.following if f.name and f.name.startswith("layer_dense_mlp.")]
            for comp in mlp_comps:
                cap = comp.capacity
                base_idx = int(comp.name.split(".")[-1])
                indices = tuple(range(base_idx, base_idx + cap))
                m_extra = self._mlp_extra_bindings(comp, cap=cap, op=m_op)
                definition, pw = replace_packed_component(
                    definition,
                    comp.name,
                    m_stage,
                    spec=m_spec,
                    weight_layouts=m_layouts,
                    sources={
                        "gate": tuple(f"layer_dense_mlp.{i}.mlp.gate_proj.weight" for i in indices),
                        "up": tuple(f"layer_dense_mlp.{i}.mlp.up_proj.weight" for i in indices),
                        "down": tuple(f"layer_dense_mlp.{i}.mlp.down_proj.weight" for i in indices),
                    },
                    extra_bindings=m_extra or None,
                    layer_indices=indices,
                )
                packed.extend(pw)
        if self.routed_moe is not None:
            stage, op = self.routed_moe
            spec = op.spec()
            layouts = dict(op.weight_layouts)
            comp_list = [f for f in definition.program.following if f.name and f.name.startswith("layer_experts.")]
            if not comp_list:
                raise ValueError("expected at least one layer_experts component in Gemma4 kernel graph")
            for comp in comp_list:
                cap = comp.capacity
                base_idx = int(comp.name.split(".")[-1])
                indices = tuple(range(base_idx, base_idx + cap))
                extra = self._moe_extra_bindings(comp, cap=cap)
                definition, pw = replace_packed_component(
                    definition,
                    comp.name,
                    stage,
                    spec=spec,
                    weight_layouts=layouts,
                    sources={
                        "gate": tuple(f"layer_experts.{i}.experts.gate.weight" for i in indices),
                        "up": tuple(f"layer_experts.{i}.experts.up.weight" for i in indices),
                        "down": tuple(f"layer_experts.{i}.experts.down.weight" for i in indices),
                    },
                    extra_bindings=extra,
                    layer_indices=indices,
                )
                packed.extend(pw)
        return definition, tuple(packed)

    @cached_property
    def definition(self) -> ProgramDefinition:
        return self._built[0]

    @cached_property
    def packed_weights(self) -> tuple:
        return self._built[1]

    def weight_registry(self):
        return self.definition.weight_registry

    def build_program(self):
        return self.definition.program
