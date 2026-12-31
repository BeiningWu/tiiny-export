# Built-in Operator Catalog

[Home](../README.md) · [XH2 Basics](xh2-basics.md) · [Architecture](../ARCHITECTURE.md) · [Contributing](../CONTRIBUTING.md) · [Device Primitives](xh2.md)

This catalog summarizes the operators provided by `tiiny-kernels`. The source of truth is [ops/__init__.py](../tiiny_kernels/ops/__init__.py), [ops/experimental.py](../tiiny_kernels/ops/experimental.py), and each operator package.

## Three Operator Tiers

1. **`@tk.kernel` DSL (dynamic codegen)**: Not registered in `ops.list_ops()`; generates device kernels directly from Python expressions and shapes. Supports elementwise RVV / 4-VP pipelines, row reductions / RMSNorm / LayerNorm / Softmax, `tl.linear` (with optional `silu`/`gelu`/`sigmoid`/`tanh`/`relu` and residual add), and fused gated FFN `tl.linear(act(tl.linear(x, w_gate)) * tl.linear(x, w_up), w_down)`. See [Supported DSL Subset](../GUIDE.md#supported-dsl-subset).
2. **28 Registered Built-in Operators (`tk.ops.list_ops()`)**: All inherit from `PlannedKernelOp`, exposing unified `KernelPlan`, `SmLayout`, and `ConfigHeader` contracts that can be audited offline without an SDK or NumPy.
3. **Unregistered Specialized, Generic W4–W8 LLM, & Experimental Operators**: Generic W4–W8 whole-layer LLM operators (`FusedW4AttentionOp`, `GQASlidingAttentionOp`, `GenericW4MlpOp`, `GenericMoEOp`, `GenericW4QkvRopeOp`), four-stream Hyper-Connections operators (`ops/hyper/`), and specialized decoder blocks (causal KV attention, QSA, GDN block/commit, small-expert compatibility paths) stay outside `ops.list_ops()`. Four reference/experimental operators are also grouped under [ops/experimental.py](../tiiny_kernels/ops/experimental.py): `AddOp`, `RvvAttentionOp`, `TeAttentionOp`, and `GatedDeltaDecodeOp`.

## Offline Inspection

Inspect operator contracts, SM peak usage, and plans with Python alone (no SDK or NumPy required):

```bash
export PYTHONPATH="$PWD/tiiny-kernels${PYTHONPATH:+:$PYTHONPATH}"
python - <<'PY'
from tiiny_kernels import ops

print(f"Registered ({len(ops.list_ops())}):", ops.list_ops())
op = ops.create_op("packed_qkv", capacity=2048)
print("spec:", op.spec())
print("sm_bytes_per_tile:", op.sm_layout.high_water)
PY
```

## Elementwise and Gather

| Registry Key | Class & Module | ABI / Ports | Summary |
| --- | --- | --- | --- |
| `add` | `AddOp` ([ops/add](../tiiny_kernels/ops/add/__init__.py)) | V1: 2 in / 1 out | Dual-core FP16 RVV elementwise add (default `(128, 128)`); also in `ops.experimental` |
| `gather_rows` | `GatherRowsOp` ([ops/gather](../tiiny_kernels/ops/gather/__init__.py)) | V1: 2 in / 1 out | Gathers `out_rows` rows from a `(table_rows, width)` FP16 table by index; supports `index_2d`, `mask_offset`, `mask_len`, `zero_align` |

## Normalization

| Registry Key | Class & Module | ABI / Ports | Summary |
| --- | --- | --- | --- |
| `residual_rmsnorm` | `ResidualRMSNormOp` ([ops/normalization](../tiiny_kernels/ops/normalization/__init__.py)) | V2: 2 in / 1 weight / 2 out | Returns `(residual_sum, rms_norm)` with shared FP16 scale; shares plan and C++ source with the DSL `residual_rms_norm` lowering |

## Linear Projections and QKV

| Registry Key | Class & Module | ABI / Ports | Summary |
| --- | --- | --- | --- |
| `linear` | `LinearOp` ([ops/linear/projection.py](../tiiny_kernels/ops/linear/projection.py)) | V1 default (2 in / 1 out); `build_weighted()` is V2 | Hand-scheduled `stream_gemm_w8` W8 SSFP8 projection (512-row staging) with optional `pack_vps`, activation, and residual add |
| `packed_qkv` | `PackedQKVOp` ([ops/qkv](../tiiny_kernels/ops/qkv/__init__.py)) | V2: packed QKV projection + norm/RoPE | Fused input norm, Q/K/V W8 projection, Q/K RMSNorm, and RoPE |
| *(unregistered)* | `LinearPlan` / `resolve_linear` ([ops/linear/plan.py](../tiiny_kernels/ops/linear/plan.py)) | V2: 1 in / 1 weight / 1 out (+ optional LUT) | Shared planner for DSL `tl.linear` supporting 256/512/768/1024-row blocks, NL activations, and residual add |

## FFN and Post-Attention Fused Subgraphs

| Registry Key | Class & Module | ABI / Ports | Summary |
| --- | --- | --- | --- |
| `swiglu` | `SwiGLUOp` ([ops/ffn](../tiiny_kernels/ops/ffn/__init__.py)) | V1: 2 in / 1 out + LUT | Standalone dual-core FP16 gated activation supporting `silu`/`gelu`/`sigmoid`/`tanh`/`relu` presets via `xh2.lut` |
| `fused_swiglu` | `FusedSwiGLUOp` ([ops/ffn/fused/op.py](../tiiny_kernels/ops/ffn/fused/op.py)) | V2: 1 in / 3 weights / 1 out + LUT | Fused W8 gate + up + activation + down FFN |
| `modulated_fused_swiglu` | `ModulatedFusedSwiGLUOp` ([ops/ffn/fused/op.py](../tiiny_kernels/ops/ffn/fused/op.py)) | V2: modulated norm + fused FFN | AdaLN/RMSNorm modulation fused directly into gated FFN |
| `post_attention` | `PostAttentionOp` ([ops/ffn/fused/op.py](../tiiny_kernels/ops/ffn/fused/op.py)) | V2: output projection + residual + norm + FFN | Fused post-attention projection, residual update, modulation, and FFN |

## Attention and Prefix Helpers

| Registry Key | Class & Module | ABI / Ports | Summary |
| --- | --- | --- | --- |
| `tiled_attention` | `TiledAttentionOp` ([ops/attention/tiled](../tiiny_kernels/ops/attention/tiled/__init__.py)) | V1: dense tiled attention + LUT | Dual-core TE tiled attention (Q128 / Q384 schedules, optional split-KV) |
| `sparse_attention` | `SparseAttentionOp` ([ops/attention/sparse](../tiiny_kernels/ops/attention/sparse/__init__.py)) | V1: block-sparse attention + LUT | Block-sparse Q384/K1024 TE attention with top-p routing |
| `split_kv_sparse_attention` | `SplitKvSparseAttentionOp` ([ops/attention/sparse](../tiiny_kernels/ops/attention/sparse/__init__.py)) | V1: split-KV sparse attention + LUT | Split prefix + current KV block-sparse attention |
| `d64_attention` | `D64AttentionOp` ([ops/attention/d64](../tiiny_kernels/ops/attention/d64/__init__.py)) | V1: head-dim 64 attention + LUT | Specialized head-width 64 TE attention |
| `d256_attention` | `D256AttentionOp` ([ops/attention/d256](../tiiny_kernels/ops/attention/d256/__init__.py)) | V1: head-dim 256 attention + LUT | Specialized head-width 256 dense TE attention |
| `d256_sparse_attention` | `D256SparseAttentionOp` ([ops/attention/d256](../tiiny_kernels/ops/attention/d256/__init__.py)) | V1: head-dim 256 sparse attention + LUT | Specialized head-width 256 block-sparse TE attention |
| `cross128_attention` | `Cross128AttentionOp` ([ops/attention/cross128](../tiiny_kernels/ops/attention/cross128/__init__.py)) | V1: head-dim 128 cross-attention + LUT | Specialized cross-attention for head-dim 128 |
| `prefix_pack_fp16` | `PrefixPackFp16Op` ([ops/attention/prefix](../tiiny_kernels/ops/attention/prefix/__init__.py)) | V1: 2 in / 1 out | Packs FP16 prefix K/V into HMFP8 cache blocks |
| `prefix_k_mean_fp16` | `PrefixKMeanFp16Op` ([ops/attention/prefix](../tiiny_kernels/ops/attention/prefix/__init__.py)) | V1: 2 in / 1 out | Computes per-block K routing means from FP16 prefix keys |
| `split_mask_prepare` | `SplitMaskPrepareOp` ([ops/attention/prefix](../tiiny_kernels/ops/attention/prefix/__init__.py)) | V1: 2 in / 1 out | Aligns split-KV masks to prefix and current capacities |
| `rvv_attention` | `RvvAttentionOp` ([ops/attention/rvv](../tiiny_kernels/ops/attention/rvv/__init__.py)) | V1: RVV attention + LUT | Reference RVV attention; also in `ops.experimental` |
| `te_attention` | `TeAttentionOp` ([ops/attention/te](../tiiny_kernels/ops/attention/te/__init__.py)) | V1: TE attention + LUT | Experimental TE attention; also in `ops.experimental` |

Unregistered causal and query-sparse attention (QSA) operators live under [ops/attention/causal/](../tiiny_kernels/ops/attention/causal/) (`CausalDecodeOp`, `CausalPrefillOp`) and [ops/attention/qsa/](../tiiny_kernels/ops/attention/qsa/) (`QsaBlockOp`, `QsaSelectOp`, `IndexAppendOp`, `IndexBlockPoolOp`, `IndexPoolOp`), using `writable_inputs` for in-place KV cache updates.

## Mixture of Experts (MoE)

| Registry Key | Class & Module | ABI / Ports | Summary |
| --- | --- | --- | --- |
| `moe_expert` | `ExpertOp` ([ops/moe/small.py](../tiiny_kernels/ops/moe/small.py)) | V2: 1 in / 3 weights / 1 out + LUT | Single W4 routed expert projection (1–256 rows; `full_k=True` merges `<=8`-row groups up to 1–128 rows) |
| `prefill_moe` | `PrefillMoEOp` ([ops/moe/prefill.py](../tiiny_kernels/ops/moe/prefill.py)) | V2: 2 in / 6 weights / 1 workspace / 1 out + LUT | Dual-core top-K routing with independent SSFP4/SSFP8 routed and shared experts (`stripes`, `schedule`: `baseline`/`wb_order`/`grouped`/`balanced`) |
| `small_batch_moe` | `SmallBatchMoEOp` ([ops/moe/small_batch.py](../tiiny_kernels/ops/moe/small_batch.py)) | V2: 2 in / 6 weights / 1 workspace / 1 out + LUT | Small-batch (T1–T16) per-row routing sharing SSFP4/SSFP8 weight loads across matching rows (`wb_order`, `prefetch`, `shared_schedule`, `route_schedule`) |
| *(unregistered)* | `GenericMoEOp` ([ops/moe/generic/op.py](../tiiny_kernels/ops/moe/generic/op.py)) | V2: generic W4–W8 top-K MoE | Generalized dual-core W4–W8 routed MoE supporting arbitrary expert counts, top-K, activations, and per-expert scaling (Qwen3-MoE, Gemma4) |
| *(unregistered)* | `SmallExpertOp` ([ops/moe/small.py](../tiiny_kernels/ops/moe/small.py)) | V2: 1 in / 3 weights / 1 out + LUT | Legacy 1–16 row single-expert compatibility path |

## Generic W4–W8 LLM Whole-Layer & Hyper-Connections Operators

| Scope | Class & Module | Summary |
| --- | --- | --- |
| Attention | `FusedW4AttentionOp` ([ops/attention/fused_w4/op.py](../tiiny_kernels/ops/attention/fused_w4/op.py)) | Fused W4–W8 input norm, QKV projection, Q/K norm, RoPE, KV cache update, attention, and output projection |
| Attention | `GQASlidingAttentionOp` ([ops/attention/gqa_sliding/op.py](../tiiny_kernels/ops/attention/gqa_sliding/op.py)) | Sliding-window GQA attention for hybrid local/global architectures (Gemma4) |
| QKV + RoPE | `GenericW4QkvRopeOp` ([ops/qkv/w4/op.py](../tiiny_kernels/ops/qkv/w4/op.py)) | Generalized W4–W8 input norm, QKV projection, Q/K norm, and RoPE |
| Dense MLP | `GenericW4MlpOp` ([ops/ffn/w4/op.py](../tiiny_kernels/ops/ffn/w4/op.py)) | Generalized dual-core W4–W8 gated MLP (SiLU / GELU-tanh) with fused RMSNorm and residual add |
| Hyper-Connections | `ops/hyper/` ([ops/hyper/__init__.py](../tiiny_kernels/ops/hyper/__init__.py)) | Four-stream Hyper-Connections expand, projection, and residual injection kernels for Qwen4-MoE |

## Recurrent / Gated DeltaNet (GDN)

| Registry Key | Class & Module | ABI / Ports | Summary |
| --- | --- | --- | --- |
| `gdr_decode` | `GatedDeltaDecodeOp` ([ops/recurrent](../tiiny_kernels/ops/recurrent/__init__.py)) | V2: 6 in / 2 out + LUT | Updates 32 independent `128x128` FP16 recurrent states and reads query (`paired_qk`); also in `ops.experimental` |
| `gdr_output` | `GatedDeltaOutputOp` ([ops/recurrent](../tiiny_kernels/ops/recurrent/__init__.py)) | V2: 3 in / 1 out + LUT | Normalizes 128-channel prefill heads, applies scale, and gates with `sigmoid(z)` |
| `gdr_prefill` | `GatedDeltaPrefillOp` ([ops/recurrent/prefill.py](../tiiny_kernels/ops/recurrent/prefill.py)) | V2: fused chunk prefill + state update | Fused dual-core GDN chunked prefill kernel |
| `gdr_thin` | `GatedDeltaThinOp` ([ops/recurrent/thin.py](../tiiny_kernels/ops/recurrent/thin.py)) | V2: thin-batch GDN update | Fused short-batch (T1–T8) GDN decode/update kernel |
| *(unregistered)* | `GatedDeltaBlockOp` ([ops/recurrent/block.py](../tiiny_kernels/ops/recurrent/block.py)) | V2: 6 in / 2 out + LUT | Paired multi-row GDR update with optional `inplace` mode |
| *(unregistered)* | `GatedDeltaCommitOp` ([ops/recurrent/commit.py](../tiiny_kernels/ops/recurrent/commit.py)) | V1: 4 in / 1 out (`writable_inputs=(1, 3)`) | Commits new conv rows and optional recurrent state to writable GM ports |

## Craft Exporter Integration in This Repository

Exporters opt in through [tiiny_export/exporters/common/craft/](../../tiiny_export/exporters/common/craft/) (`CompilePolicy`, `pipeline.py`, `worker.py`, `kernels.py`, `packed.py`):

| Family | Exporter | Integrated `tiiny_kernels` Path |
| --- | --- | --- |
| **LLM** | [qwen3](../../tiiny_export/exporters/llm/qwen3/craft/export.py) | Whole-layer W4–W8 `FusedW4AttentionOp`, `GenericW4MlpOp`, and `@tk.kernel` DSL `head_norm` via `CompilePolicy` |
| **LLM** | [qwen3_moe](../../tiiny_export/exporters/llm/qwen3_moe/craft/export.py) | Whole-layer W4–W8 `FusedW4AttentionOp` and `GenericMoEOp` via `CompilePolicy` and `replace_packed_component` |
| **LLM / VLM** | [gemma4](../../tiiny_export/exporters/llm/gemma4/craft/export.py) | Whole-layer W4–W8 `FusedW4AttentionOp`, `GenericW4MlpOp`, and `GenericMoEOp` via `CompilePolicy` |
| **LLM / VLM** | [qwen4_moe](../../tiiny_export/exporters/llm/qwen4_moe/craft/export.py) | W4/W8 `SmallBatchMoEOp` / `PrefillMoEOp`, `GatedDeltaDecodeOp`, `CausalDecodeOp` / `CausalPrefillOp` (`ctx=2048`), and QSA indexed attention (`ctx=8192`) via `CompilePolicy` |
| **Common Craft** | [common/craft](../../tiiny_export/exporters/common/craft/kernels.py) | `CompilePolicy` dual-track routing, frozen `ResolvedKernelBinding`, `PackedWeight` / `pack_layer_weights` / `replace_packed_component`, `packed_kv_cache`, and prefix/split-KV/attention binding helpers |
