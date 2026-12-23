"""Run text or image decisions with an exported KnowLine Qwen3.5 package."""

from __future__ import annotations

import argparse
import json
import sys
from functools import partial
from pathlib import Path
from typing import Any

from tiiny_example.common.logging import get_logger, setup_logging
from tiiny_example.jev.knowline_qwen3_5.model import KnowLineModel


HERE = Path(__file__).resolve().parent


def _read_request(source: str | None, images: list[Path]) -> tuple[dict[str, Any], Path]:
    if source == "-":
        return json.load(sys.stdin), Path.cwd()
    if source is None:
        examples = ("text.json", "vision.json", "vision_pair.json")
        if len(images) >= len(examples):
            raise ValueError("For more than two images supply a matching --request file")
        path = HERE / "examples" / examples[len(images)]
    else:
        path = Path(source).expanduser()
    return json.loads(path.read_text(encoding="utf-8")), path.parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, help="Path to the exported runtime package directory")
    parser.add_argument("--request", help="Local JSON with state and questions, or - for stdin")
    parser.add_argument(
        "--image-path",
        "--image",
        type=Path,
        action="append",
        default=[],
        help="Override image paths in prompt order. Repeat for multiple images.",
    )
    parser.add_argument("--output", type=Path, help="Write the decision JSON to this file instead of stdout")
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    parser.add_argument(
        "--profile",
        type=int,
        nargs="?",
        const=10,
        metavar="N",
        help="Report the first request and N warm repetitions on stderr (default 10)",
    )
    args = parser.parse_args()
    if args.profile is not None and args.profile < 1:
        parser.error("--profile requires a positive number of warm repetitions")
    try:
        request, image_dir = _read_request(args.request, args.image_path)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    setup_logging(args.log_level)
    logger = get_logger(__name__)
    with KnowLineModel(args.model_dir) as model:
        run_request = partial(model.decide, request, image_dir=image_dir, image_paths=args.image_path or None)
        if args.profile is None:
            result, stats = run_request()
        else:
            from tiiny_example.jev.knowline_qwen3_5.profiling import profile

            result, stats = profile(model, run_request, args.profile)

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
