# KnowLine Qwen3.5 Decision Models

## Supported Model Types

All ten models use the dense Qwen3.5 backbone and require `transformers >= 5.2.0` for export.

| Model type | Default model | Text layers |
|---|---|---|
| `knowline_0.8b_gen1` | `PelaAI/KnowLine-0.8B-Gen1` | 24 |
| `knowline_2b_gen1` | `PelaAI/KnowLine-2B-Gen1` | 24 |
| `knowline_4b_gen1` | `PelaAI/KnowLine-4B-Gen1` | 32 |
| `knowline_4b_gen2` | `PelaAI/KnowLine-4B-Gen2` | 32 |
| `knowline_4b_gen3` | `PelaAI/KnowLine-4B-Gen3` | 32 |
| `knowline_4b_gen4` | `PelaAI/KnowLine-4B-Gen4` | 32 |
| `knowline_4b_gen5` | `PelaAI/KnowLine-4B-Gen5` | 32 |
| `knowline_4b_gen5_5` | `PelaAI/KnowLine-4B-Gen5.5` | 32 |
| `knowline_9b_gen1` | `PelaAI/KnowLine-9B-Gen1` | 32 |
| `knowline_9b_gen2` | `PelaAI/KnowLine-9B-Gen2` | 32 |

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `vision_encoder` | Single dynamic bucket, up to 2304 patches | Craft | Encode each image and merge patches into up to 576 image tokens. |
| `llm` | Prefill `[256]`, context 65536 | Craft | Update the KV and Gated DeltaNet caches and return vocabulary logits for the last valid token. |

```bash
tiiny-export --model-type knowline_4b_gen3 --model-dir /models/KnowLine-4B-Gen3 --max-concurrent 1
```

After copying the exported package to Tiiny Pocket, run the
[KnowLine demo](../../../tiiny_export/vendor/tiiny_example/tiiny_example/jev/knowline_qwen3_5/README.md)
with a JSON request containing `state` and `questions`. Use `--request -` for standard input.

```bash
python -m tiiny_example.jev.knowline_qwen3_5.demo \
    --model-dir /data/tiiny-export/KnowLine-4B-Gen3 --request request.json
```

## Model Module Partitioning

- **Runtime** — Format one prompt per question, embed text tokens and insert image features in prompt order.
  Questions in a request reuse image features. The runtime resets KV, recurrent and convolution states before each
  question and preserves them across its chunks. It scores the candidate labels using the final chunk's logits.
- **Craft graphs** — The vision encoder processes the active patches. The language graph alternates three Gated
  DeltaNet layers with one causal full-attention layer, then applies final normalization and the LM head.
- **Package assets** — The package contains `token_embedding.safetensors`, tokenizer and processor files, and a
  graph, port map and weight manifest for each stage.

## Notes and Limitations

- Use a dense checkpoint with `vision_config`, vision weights, `tokenizer.json`, `tokenizer_config.json`
  and `preprocessor_config.json`. Both stages are required to package the model, including for text-only use.
- Keep `temperatures.json` when supplied by the checkpoint. The runtime uses it for per-type scoring
  temperatures and defaults to 1.0 for any type without an override.
- The 768 × 768 vision profile uses 16 × 16 patches and 2 × 2 merging. Image tokens count toward the
  65536-token limit per question. See the [LLM ABI](../common/llm-abi.md) and [RoPE conventions](../common/rope.md).
- The runtime supplies `valid`, `current` and `linear_mask` for each chunk and three position vectors for M-RoPE.
  Each decision uses prefill only.
- The demo defaults to one read for all packages. Pass `--read-twice` at inference time to use the
  Gen5.5 layout for text-only requests of up to 3000 tokens. This requires no graph changes.
- Text weights default to 4-bit SSFP and vision weights to 8-bit SSFP. Use `--int8` for 8-bit text weights.
  The full-attention KV cache uses HMFP8.

## License and Attribution

The [Craft implementation](../../../tiiny_export/exporters/jev/knowline_qwen3_5/craft/) adapts this project's
[Qwen3.5 exporter](../llm/qwen3_5.md#license-and-attribution) for prefill-only scoring.
The [demo](../../../tiiny_export/vendor/tiiny_example/tiiny_example/jev/knowline_qwen3_5/decision.py)
adapts prompt formatting and label scoring from PelaAI's
[`knowline_server.py` at `74f7a9e5bd05`](https://huggingface.co/PelaAI/KnowLine-4B-Gen3/blob/74f7a9e5bd05fe1cae7bb3dca4c41e54a7a79630/knowline_server.py)
for serial execution on Tiiny Pocket. That file identifies its license as MIT and credits
`llm2jev` 0.6.1 (Copyright © 2026 AnyJev contributors). Check the terms of the selected checkpoint before distributing a package.

The optional Read Twice mode follows the request layout in
[KnowLine-4B-Gen5.5 at `890ecc3765a1`](https://huggingface.co/PelaAI/KnowLine-4B-Gen5.5/blob/890ecc3765a16c8e22b884807e19827fa695eb9a/knowline_layout.py)
(Apache-2.0 repository). The runtime selects the layout per request and reuses the same chunked prefill graph.
