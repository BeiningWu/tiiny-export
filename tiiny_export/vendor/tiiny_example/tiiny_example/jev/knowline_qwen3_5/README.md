# KnowLine Qwen3.5

Run text or image decisions with an exported dense KnowLine package. Complete the
[installation](../../../README.md#install) first. Run these commands from the TiinyExample directory.

## Command line

Supply a JSON request containing `state` and a nonempty `questions` object. The same request
format works for files and standard input.

| Option | Required | Purpose |
| --- | --- | --- |
| `--model-dir` | Yes | Exported KnowLine package directory. |
| `--request` | Yes | JSON file path or `-` for standard input. |
| `--image-path` | No | Override the image paths in `state`. Repeat once per image, in prompt order. |
| `--output` | No | Write JSON to a file. Defaults to stdout. |
| `--log-level` | No | DEBUG, INFO, WARNING or ERROR. Defaults to INFO. Logs go to stderr. |
| `--read-twice` | No | Repeat eligible text prompts. Defaults to a single read. |

### Requests in the source tree

[text.json](examples/text.json) uses the refund and customer tone questions from the
[KnowLine-4B-Gen3 Quickstart](https://huggingface.co/PelaAI/KnowLine-4B-Gen3/blob/74f7a9e5bd05fe1cae7bb3dca4c41e54a7a79630/README.md#quickstart).
The CLI selects the model with `--model-dir`, so the request omits the server's `model` field.

TiinyExample adds [one-photo](examples/vision.json) and [two-photo](examples/vision_pair.json)
requests using KnowLine's chat format. Supply local photographs with `--image-path`.
The three JSON files are available in the source tree and omitted from the wheel.

```bash
MODEL_DIR=/path/to/KnowLine-4B-Gen3
EXAMPLES=tiiny_example/jev/knowline_qwen3_5/examples
python -m tiiny_example.jev.knowline_qwen3_5.demo --model-dir "$MODEL_DIR" --request "$EXAMPLES/text.json"
python -m tiiny_example.jev.knowline_qwen3_5.demo --model-dir "$MODEL_DIR" \
    --request "$EXAMPLES/vision.json" --image-path dog.jpg
python -m tiiny_example.jev.knowline_qwen3_5.demo --model-dir "$MODEL_DIR" \
    --request "$EXAMPLES/vision_pair.json" --image-path dog.jpg --image-path cat.jpg
```

### Text from standard input

```bash
MODEL_DIR=/path/to/KnowLine-4B-Gen3
python -m tiiny_example.jev.knowline_qwen3_5.demo --model-dir "$MODEL_DIR" --request - <<'JSON'
{
  "state": "Customer: my order arrived broken, I want my money back.",
  "questions": {
    "refund": {
      "type": "noul",
      "instructions": "Should the agent offer a refund?"
    },
    "tone": {
      "type": "choice",
      "instructions": "Customer tone?",
      "criteria": {
        "angry": "Angry",
        "neutral": "Neutral",
        "happy": "Happy"
      }
    }
  }
}
JSON
```

### Images from a request file

Place each image in a user message's `content` array. For example, save this request as
`question.json` next to a local `sample.jpg`.

```json
{
  "state": [
    {
      "role": "user",
      "content": [
        {"type": "image", "image": "sample.jpg"},
        {"type": "text", "text": "Inspect the photograph."}
      ]
    }
  ],
  "questions": {
    "animal": {
      "type": "choice",
      "instructions": "Which animal is the main subject?",
      "criteria": {"cat": "Cat", "dog": "Dog", "bird": "Bird", "rabbit": "Rabbit"}
    },
    "coat": {
      "type": "choice",
      "instructions": "Which description best matches the animal's coat?",
      "criteria": {"white": "Mostly white", "striped": "Brown or gray with dark stripes", "black": "Mostly black"}
    },
    "grass": {"type": "noul", "instructions": "Is the animal sitting on green grass?"}
  }
}
```

```bash
python -m tiiny_example.jev.knowline_qwen3_5.demo --model-dir "$MODEL_DIR" --request question.json
python -m tiiny_example.jev.knowline_qwen3_5.demo --model-dir "$MODEL_DIR" --request question.json \
    --image-path another.jpg --output answer.json
```

Absolute paths work directly. Relative paths in a request file start at that file's directory.
Relative paths on stdin and in `--image-path` start at the working directory.

For multiple images, add one image part per photograph in `state`. To override their paths,
supply exactly one `--image-path` per image part, in the same order. Overrides keep the original
questions and the placement of each image in the conversation.

## Read Twice

Use `--read-twice` or `model.decide(request, read_twice=True)` to repeat the non-system turns,
instruction and labeled question inside each prompt. The assistant answers once. Omit
`--read-twice` for the default single read on every package.

Following [KnowLine Gen5.5](https://huggingface.co/PelaAI/KnowLine-4B-Gen5.5#what-changed-in-gen55),
only text requests of at most 3000 tokens qualify. The limit counts the shared prefix once
and all question suffixes before repetition. Images and longer requests keep their original
prompts. Usage reports the actual tokens processed across questions, including repetitions.

## Results and limits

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
