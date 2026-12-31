"""D3 layer-major prefill with windowed projections and full-prompt attention."""

from __future__ import annotations

from dataclasses import dataclass

import tiiny_ir as tir

from tiiny_export.exporters.common.craft.attention import StaticAttentionStage, qkv_workspace_specs
from tiiny_export.exporters.common.craft.dynamic import preferred_static_attention_config
from tiiny_export.exporters.common.craft.graph import ComponentGraph, GraphBuilder, KeepToAttentionMask
from tiiny_export.exporters.common.craft.llm import QuantPrecision
from tiiny_export.exporters.common.craft.schedule import CopyHidden, chunked_prefill_cursors, copy_windowed_prefix

from .model import (
    D3CraftConfig,
    D3FullPostAttention,
    D3FullProjection,
    D3LinearLayer,
    D3Readout,
    D3ResetGDN,
    D3Rope,
)
from .weights import register_constants


@dataclass(frozen=True)
class D3Graph:
    """One right-padded prompt. The binary mask keeps the first active_tokens positions."""

    config: D3CraftConfig
    capacity: int
    window: int
    context_length: int
    precision: QuantPrecision

    def __post_init__(self) -> None:
        if self.window <= 0 or self.window % 64:
            raise ValueError("D3 window must be a positive multiple of 64")
        if self.capacity <= 0 or self.capacity % self.window:
            raise ValueError("D3 capacity must be a positive multiple of the window")
        if not self.capacity <= self.context_length <= self.config.max_position_embeddings:
            raise ValueError("D3 position table must cover the prompt and fit the checkpoint")
        if self.precision.cache_hmfp and self.config.head_dim % 64:
            raise ValueError("HMFP8 key packing needs a head dimension divisible by 64")

    def build(self) -> ComponentGraph:
        cfg, precision = self.config, self.precision
        capacity, window = self.capacity, self.window
        windows = capacity // window
        hidden_spec = tir.TensorSpec((1, capacity, cfg.hidden_size))
        hidden_window = (1, window, cfg.hidden_size)
        position_spec = tir.TensorSpec((capacity,), "int32")
        inputs = {
            "hidden": hidden_spec,
            "time_position_ids": position_spec,
            "height_position_ids": position_spec,
            "width_position_ids": position_spec,
            "active_tokens": tir.TensorSpec((1,), "int32"),
            "linear_mask": tir.TensorSpec((1, capacity)),
        }
        outputs = {"logits": tir.TensorSpec((1, 1, D3Readout.num_codes))}
        builder = GraphBuilder(precision.attention_weights)
        graph = tir.GraphBuilder(inputs)
        hidden, time_ids, height_ids, width_ids, active, keep = graph.inputs
        state = graph.buffer(hidden_spec, name="hidden_workspace")
        residual = graph.buffer(hidden_spec, name="residual_workspace")
        copy_windowed_prefix(
            graph,
            builder.stage(CopyHidden()),
            hidden,
            state,
            active,
            capacity=capacity,
            window_size=window,
            window_shape=hidden_window,
        )

        # The three position axes refer to the whole prompt, including image tokens.
        rope = builder.stage(
            D3Rope(context_length=self.context_length, rotary_dim=cfg.rotary_dim, sequence_length=window)
        )
        rope_spec = tir.TensorSpec((1, 1, capacity, cfg.rotary_dim))
        rope_window = (1, 1, window, cfg.rotary_dim)
        cosine = graph.buffer(rope_spec, name="rope_cos")
        sine = graph.buffer(rope_spec, name="rope_sin")
        with graph.loop(1) as once:
            with graph.loop(active, capacity=windows, tile=window) as index:
                graph.call(
                    rope,
                    graph.view(time_ids, (window,), axis=0, index=index),
                    graph.view(height_ids, (window,), axis=0, index=index),
                    graph.view(width_ids, (window,), axis=0, index=index),
                    outputs=(
                        graph.view(cosine, rope_window, axis=2, index=index),
                        graph.view(sine, rope_window, axis=2, index=index),
                    ),
                    layer=once,
                )
        mask_shape = (1, 1, 1, capacity)
        mask = graph.buffer(tir.TensorSpec(mask_shape), name="attention_mask")
        graph.call(
            builder.stage(KeepToAttentionMask()),
            graph.view(keep, mask_shape),
            outputs=(graph.view(mask, mask_shape, axis=3),),
        )

        reset_gdn = D3ResetGDN(cfg)
        scan = graph.buffer(tir.TensorSpec(reset_gdn.state_shape), name="gdn_state")
        clear = builder.stage(reset_gdn)
        reset, count, advance = chunked_prefill_cursors(window)
        prefix = "language_model.layers"
        interval = cfg.full_attention_interval
        linear = [
            builder.stage(
                D3LinearLayer(
                    cfg, sequence_length=window, bits=precision.attention_weights, ffn_bits=precision.ffn_weights
                ),
                prefix,
                indices=range(offset, cfg.num_hidden_layers, interval),
            )
            for offset in range(interval - 1)
        ]

        # Preserve GQA grouping in the workspaces. Each group of Q heads shares one KV head.
        heads, kv_heads, dim = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        kv_precision = "hmfp8" if precision.cache_hmfp else "float16"
        q_spec = tir.TensorSpec((1, heads, capacity, dim))
        _, k_spec, v_spec = qkv_workspace_specs((1, kv_heads, capacity, dim), kv_precision=kv_precision)
        query = graph.buffer(q_spec, name="query", native=True)
        key = graph.buffer(k_spec, name="key", native=True)
        value = graph.buffer(v_spec, name="value", native=True)
        gate = graph.buffer(tir.TensorSpec((1, capacity, heads * dim)), name="gate")
        context = graph.buffer(q_spec, name="context")
        q_window = (1, heads, window, dim)
        kv_window = (1, kv_heads, window, dim)
        gate_window = (1, window, heads * dim)
        full_indices = range(interval - 1, cfg.num_hidden_layers, interval)
        projection = builder.stage(
            D3FullProjection(cfg, sequence_length=window, bits=precision.attention_weights, kv_precision=kv_precision),
            prefix,
            indices=full_indices,
        )
        # Each equal-head branch after GQA lowering has kv_heads heads.
        tiles, head_tile = preferred_static_attention_config(kv_heads, dim, capacity=capacity)
        attention = builder.stage(
            StaticAttentionStage(tiles=tiles, head_tile=head_tile, prescaled=True), native_io=True
        )
        post = builder.stage(
            D3FullPostAttention(
                cfg, sequence_length=window, bits=precision.attention_weights, ffn_bits=precision.ffn_weights
            ),
            prefix,
            indices=full_indices,
        )

        # Four layers per iteration return the hidden states to the same ping-pong buffer.
        with graph.loop(len(full_indices)) as group:
            for slot, stage in enumerate(linear):
                history, _ = graph.call(
                    clear,
                    active,
                    outputs=(f"conv_{slot}", graph.view(scan, reset_gdn.state_shape, axis=0)),
                    layer=group,
                )
                offset = graph.call(reset, active)
                with graph.loop(active, capacity=windows, tile=window) as index:
                    current = graph.call(count, active, offset)
                    graph.call(
                        stage,
                        graph.view(state, hidden_window, axis=1, index=index),
                        graph.view(keep, (1, window), axis=1, index=index),
                        current,
                        history,
                        scan,
                        outputs=(graph.view(residual, hidden_window, axis=1, index=index), history),
                        layer=group,
                    )
                    graph.call(advance, offset, outputs=(offset,))
                state, residual = residual, state

            # Finish all K/V projections before any query can read them.
            with graph.loop(active, capacity=windows, tile=window) as index:
                graph.call(
                    projection,
                    graph.view(state, hidden_window, axis=1, index=index),
                    graph.view(cosine, rope_window, axis=2, index=index),
                    graph.view(sine, rope_window, axis=2, index=index),
                    graph.view(keep, (1, window), axis=1, index=index),
                    outputs=(
                        graph.view(query, q_window, axis=2, index=index),
                        graph.view(key, kv_window, axis=2, index=index),
                        graph.view(value, kv_window, axis=2, index=index),
                        graph.view(gate, gate_window, axis=1, index=index),
                    ),
                    layer=group,
                )
            graph.call(
                attention,
                query,
                key,
                value,
                mask,
                active,
                outputs=(graph.view(context, q_spec.shape),),
                layer=group,
            )
            with graph.loop(active, capacity=windows, tile=window) as index:
                graph.call(
                    post,
                    graph.view(state, hidden_window, axis=1, index=index),
                    graph.view(context, q_window, axis=2, index=index),
                    graph.view(gate, gate_window, axis=1, index=index),
                    outputs=(graph.view(residual, hidden_window, axis=1, index=index),),
                    layer=group,
                )
            state, residual = residual, state

        logits = graph.call(builder.stage(D3Readout(cfg, bits=precision.head_weights)), state, active)
        program = graph.build({"logits": logits})
        register_constants(self, builder.bindings.registry)
        return builder.finish(f"d3_prefill_{capacity}", "llm", program, inputs, outputs)
