"""Run text or image decisions with an exported KnowLine Qwen3.5 package."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from tiiny_example.common.logging import get_logger, setup_logging
from tiiny_example.jev.knowline_qwen3_5.decision import TWICE_MAX_TOKENS
from tiiny_example.jev.knowline_qwen3_5.model import KnowLineModel


def _read_request(source: str) -> tuple[dict[str, Any], Path]:
    """Return the request and the base directory for image paths in its state."""
    if source == "-":
        request = json.load(sys.stdin)
        image_dir = Path.cwd()
    else:
        path = Path(source).expanduser()
        request = json.loads(path.read_text(encoding="utf-8"))
        image_dir = path.parent
    if not isinstance(request, dict) or "state" not in request:
        raise ValueError("Expected a JSON object with state and questions")
    if not isinstance(request.get("questions"), dict) or not request["questions"]:
        raise ValueError("Expected a nonempty questions object")
    return request, image_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--model-dir", required=True, help="Path to the exported runtime package directory")
    parser.add_argument("--request", required=True, help="JSON file with state and questions, or - for stdin")
    parser.add_argument(
        "--read-twice",
        action="store_true",
        help=f"Repeat text-only requests of up to {TWICE_MAX_TOKENS} tokens within each prompt (default off)",
    )
    parser.add_argument(
        "--image-path",
        type=Path,
        action="append",
        default=[],
        help="Override image paths in state. Supply one path per image in prompt order.",
    )
    parser.add_argument("--output", type=Path, help="Write the decision JSON to this file instead of stdout")
    parser.add_argument("--log-level", type=str.upper, choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    args = parser.parse_args()
    try:
        request, image_dir = _read_request(args.request)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    setup_logging(args.log_level)
    logger = get_logger(__name__)
    with KnowLineModel(args.model_dir) as model:
        try:
            result, stats = model.decide(
                request, image_dir=image_dir, image_paths=args.image_path or None, read_twice=args.read_twice
            )
        except (ValueError, OSError) as exc:
            parser.error(str(exc))

    logger.info(
        "questions=%d input_tokens=%d chunks=%d prefill=%.3fs (%.2f tok/s) kernel=%.3fs score=%.3fs total=%.3fs",
        len(result["answers"]),
        result["usage"]["input_tokens"],
        stats["chunks"],
        stats["prefill_seconds"],
        stats["prefill_tps"],
        stats["kernel_seconds"],
        stats["score_seconds"],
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
