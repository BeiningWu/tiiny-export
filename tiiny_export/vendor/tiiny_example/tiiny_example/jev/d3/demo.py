"""Run text or image decisions with an exported D3 package on XH2."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from tiiny_example.common.logging import get_logger, setup_logging
from tiiny_example.jev.d3.model import D3Model


def _read_request(source: str, image_paths: list[str]) -> tuple[Any, dict[str, Any], list[Path]]:
    """Resolve JSON image paths relative to the request and CLI overrides relative to the working directory."""
    directory = Path.cwd()
    if source == "-":
        request = json.load(sys.stdin)
    else:
        path = Path(source).expanduser()
        request = json.loads(path.read_text(encoding="utf-8"))
        if not image_paths:
            directory = path.absolute().parent
    if not isinstance(request, dict) or "state" not in request:
        raise ValueError("Expected a JSON object with state and questions")
    questions = request.get("questions")
    if not isinstance(questions, dict) or not questions:
        raise ValueError("Expected a nonempty questions object")
    if request.get("videos") not in (None, []):
        raise ValueError("This D3 demo accepts text and local images only")
    images = image_paths or request.get("images")
    if images is None:
        images = []
    if not isinstance(images, list) or any(not isinstance(item, str) or not item for item in images):
        raise ValueError("images must be a list of local file paths")
    paths = [directory / Path(item).expanduser() for item in images]
    return request["state"], questions, paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--model-dir", required=True, help="Path to the exported runtime package directory")
    parser.add_argument("--request", required=True, help="JSON file with state and questions, or - for stdin")
    parser.add_argument(
        "--image-path",
        action="append",
        default=[],
        help="Override the JSON image list. Repeat for multiple local images in prompt order.",
    )
    parser.add_argument("--output", type=Path, help="Write the decision JSON to this file instead of stdout")
    parser.add_argument("--log-level", type=str.upper, choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    args = parser.parse_args()
    try:
        state, questions, images = _read_request(args.request, args.image_path)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    setup_logging(args.log_level)
    logger = get_logger(__name__)
    with D3Model(args.model_dir) as model:
        try:
            result, stats = model.decide(state=state, questions=questions, images=images)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))

    logger.info(
        "questions=%d input_tokens=%d prefill=%.3fs kernel=%.3fs total=%.3fs",
        len(result["answers"]),
        result["usage"]["input_tokens"],
        stats["prefill_seconds"],
        stats["kernel_seconds"],
        stats["total_seconds"],
    )
    if stats.get("image_tokens"):
        logger.info(
            "image_tokens=%d vision=%.3fs vit_kernel=%.3fs",
            stats["image_tokens"],
            stats["vision_seconds"],
            stats["vision_kernel_seconds"],
        )
    document = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    if args.output:
        path = args.output.expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(document + "\n", encoding="utf-8")
        logger.info("Saved decision to %s", path)
    else:
        print(document)


if __name__ == "__main__":
    main()
