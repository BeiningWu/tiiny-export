# D3

Use an exported [D3 package](../../../../../../docs/models/jev/d3.md) on Tiiny Pocket.
Complete the [installation](../../../README.md#install) and run these commands from the TiinyExample directory.

## Command line

Each request supplies a `state` and a nonempty `questions` object. The state can be text or a JSON value.
Images are optional. The caller provides the questions for both text and image requests.

| Option | Required | Purpose |
| --- | --- | --- |
| `--model-dir` | Yes | Exported D3 package directory. |
| `--request` | Yes | JSON file path or `-` for standard input. |
| `--image-path` | No | Local image path. Repeat in prompt order to replace the entire JSON image list. |
| `--output` | No | Write the result to a JSON file. Defaults to stdout. |
| `--log-level` | No | DEBUG, INFO, WARNING or ERROR. Defaults to INFO. Logs go to stderr. |

### Text from standard input

```bash
MODEL_DIR=/path/to/d3
python -m tiiny_example.jev.d3.demo --model-dir "$MODEL_DIR" --request - <<'JSON'
{
  "state": "I ordered a blue shirt but received a red one.",
  "questions": {
    "route": {
      "type": "choice",
      "instructions": "Which team should handle this request?",
      "criteria": {"returns": "Refunds and exchanges", "billing": "Payment problems"}
    },
    "wrong_item": {"type": "noul", "instructions": "Did the customer receive the wrong item?"}
  }
}
JSON
```

### Images from a request file

Save the following request as `question.json` next to a local `photo.jpg`.

```json
{
  "state": "Inspect the photograph.",
  "images": ["photo.jpg"],
  "questions": {
    "animal": {
      "type": "choice",
      "instructions": "Which animal is in the photograph?",
      "criteria": {"dog": "Dog", "cat": "Cat", "other": "Other or neither"}
    }
  }
}
```

```bash
python -m tiiny_example.jev.d3.demo --model-dir "$MODEL_DIR" --request question.json
python -m tiiny_example.jev.d3.demo --model-dir "$MODEL_DIR" --request question.json \
    --image-path another.jpg --output answer.json
```

Paths in the JSON file are relative to that file's directory. Paths on stdin and paths passed
with `--image-path` are relative to the working directory. Every question sees all the images.

## Python API

Pass keyword arguments directly to `decide`. An image path can be a string or a `pathlib.Path`.
Relative paths use the working directory. Omit `images` for text-only requests.

```python
from tiiny_example.jev.d3.model import D3Model

with D3Model("/path/to/d3") as model:
    result, stats = model.decide(
        state="Inspect the photograph.",
        questions={"dog": {"type": "noul", "instructions": "Is there a dog in the photograph?"}},
        images=["photo.jpg"],
    )
    print(result["answers"]["dog"])
```

## Results and limits

- `choice` returns the winning key and probabilities in the given option order (1–255 options).
- `noul` returns the probability of true. The two answer codes represent false and true, in that order.
- `score` takes 2–10 ordered levels and returns the expected zero-based level and its distribution.

The runtime accepts local images and encodes each image once per request. Each question uses one
bidirectional prefill. The 4096-token limit includes image tokens and the complete question template.
An overlong question returns `max_length_exceeded` without truncation. The readout scores answer codes
directly, so `usage.output_tokens` is zero. The Python API returns timing statistics separately in `stats`.
