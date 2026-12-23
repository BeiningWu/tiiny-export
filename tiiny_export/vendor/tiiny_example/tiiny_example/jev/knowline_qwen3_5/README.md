# KnowLine Qwen3.5

Run text or image decisions with an exported dense KnowLine package. Complete the
[installation](../../../README.md#install) first. Run these commands from the TiinyExample directory.

```bash
MODEL_DIR=/path/to/KnowLine-4B-Gen3
python -m tiiny_example.jev.knowline_qwen3_5.demo --model-dir "$MODEL_DIR"

python -m tiiny_example.jev.knowline_qwen3_5.demo --model-dir "$MODEL_DIR" --read-twice

python -m tiiny_example.jev.knowline_qwen3_5.demo --model-dir "$MODEL_DIR" \
    --image-path dog.jpg --image-path cat.jpg
```

With no `--request`, the demo selects the [text](examples/text.json), [one-image](examples/vision.json)
or [two-image](examples/vision_pair.json) example based on the number of `--image-path` arguments.
Supply your own local images. Repeat `--image-path` in prompt order to replace all image paths.
The demo resolves paths in JSON relative to the request file, and command-line paths and
standard input relative to the current directory.

## Read Twice

Use `--read-twice` or `model.decide(request, read_twice=True)` to repeat the non-system turns,
instruction and labeled question inside each prompt. The assistant answers once. Omit
`--read-twice` for the default single read on every package.

Following [KnowLine Gen5.5](https://huggingface.co/PelaAI/KnowLine-4B-Gen5.5#what-changed-in-gen55),
only text requests of at most 3000 tokens qualify. The limit counts the shared prefix once
and all question suffixes before repetition. Images and longer requests keep their original
prompts. Usage reports the actual tokens processed across questions, including repetitions.

## Custom requests

```bash
python -m tiiny_example.jev.knowline_qwen3_5.demo --model-dir "$MODEL_DIR" --request - <<'JSON'
{
  "state": "The customer wants a larger size in the same color.",
  "questions": {
    "intent": {
      "type": "choice",
      "instructions": "What does the customer want?",
      "criteria": {"return": "A refund", "exchange": "An exchange"}
    }
  }
}
JSON
```

Each question uses a separate prefill. A `choice` returns the winning key and option probabilities,
`noul` returns the probability of yes, and `score` returns the expected zero-based level index.
See [decision.py](decision.py) for the KnowLine prompt and candidate labels. Only the final chunk
returns vocabulary logits. The response counts one output token per question without running decode.

The runtime reads optional per-question-type temperatures from `temperatures.json` in the
package's tokenizer directory. Missing entries default to 1.0. For 0.8B Gen1, 2B Gen1 and
9B Gen2, keep this file from the original checkpoint to reproduce the official `score` calibration.

The runtime encodes each image once per request. The model resets KV, recurrent and convolution
buffers before each question and keeps them across its 256-token chunks. Each prompt, including
all image tokens, must fit the exported context length.

Results go to stdout as JSON or to `--output <file>`. Timing and throughput go to stderr.
