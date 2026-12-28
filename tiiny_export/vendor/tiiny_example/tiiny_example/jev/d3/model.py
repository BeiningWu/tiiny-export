"""Text and image D3 decisions with the exported XH2 bidirectional Prefill graph."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file

from tiiny_example.architectures.qwen3_vl.dynamic import build_dynamic_qwen_vision_inputs, resolve_qwen_vision_head_dims
from tiiny_example.architectures.qwen3_vl.image_processor import Qwen3VLImageProcessor
from tiiny_example.architectures.qwen3_vl.rope import find_image_token_spans, get_mrope_position_ids
from tiiny_example.common.dynamic_vision import run_dynamic_vision
from tiiny_example.common.logging import get_logger
from tiiny_example.common.runtime.resources import SessionOwner
from tiiny_example.common.runtime.session import HmSession
from tiiny_example.common.runtime.weights import install_weight_packages
from tiiny_example.common.tokenizers.tokenizer_utils import build_tokenizer_from_dir
from tiiny_example.jev.d3.decision import (
    FORMAT_ID,
    MAX_OPTIONS,
    answer,
    answer_codes,
    describe,
    normalize_question,
    render,
)


logger = get_logger(__name__)


class D3Model(SessionOwner):
    """Score questions sequentially with the resident language graph and its 255-way readout."""

    def __init__(self, model_dir: str | Path, weight_manager: Any | None = None) -> None:
        with self.loading_sessions(weight_manager):
            self._load_package(model_dir)

    def _load_package(self, model_dir: str | Path) -> None:
        start = time.perf_counter()
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.config = config = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        tokenizer_dir = self.model_dir / config["tokenizer_dir"]
        decision = json.loads((tokenizer_dir / "decision_config.json").read_text(encoding="utf-8"))
        if not isinstance(decision, dict):
            raise ValueError("D3 decision_config.json must contain an object")
        decision.setdefault("prompt", "d3")
        expected = {
            "format_version": 1,
            "format_id": FORMAT_ID,
            "prompt": "d3",
            "attention_mode": "noncausal_full_attention",
            "pooling": "last",
        }
        for name, value in expected.items():
            if decision.get(name) != value:
                raise ValueError(f"Expected D3 {name}={value!r}, got {decision.get(name)!r}")
        self.temperature = float(decision.get("temperature", 1.0))
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("D3 temperature must be positive and finite")
        self.tokenizer = build_tokenizer_from_dir(tokenizer_dir)
        self.codes, code_ids = answer_codes(self.tokenizer)
        if self.codes != decision["codes"] or code_ids != decision["token_ids"]:
            raise ValueError("Tokenizer and decision_config.json disagree on D3 answer codes")
        self.embedding_weight = load_file(str(self.model_dir / config["embedding_path"]), device="cpu")["weight"]
        self.prefill_length = int(config["prefill_length"])
        self.context_length = min(self.prefill_length, int(config["context_length"]))
        if decision.get("max_length") is not None:
            self.context_length = min(self.context_length, int(decision["max_length"]))
        installed = install_weight_packages(config, self.model_dir, self.weight_manager, components=("llm",))
        if installed != ["llm"]:
            raise ValueError(f"Expected llm weight package, got {installed}")
        self.prefill = self.open_session(
            self.model_dir / config["prefill_path"], ports_path=self.model_dir / config["prefill_ports_path"]
        )
        self.prefill.require_outputs(("logits",))
        expected_shape = (1, self.prefill_length, self.embedding_weight.shape[1])
        if self.prefill.input_shape("hidden") != expected_shape or self.embedding_weight.dtype != torch.float16:
            raise ValueError(f"Expected FP16 embedding and hidden shape {expected_shape}")
        if self.prefill.output_shape("logits") != (1, 1, MAX_OPTIONS):
            raise ValueError(f"Unexpected D3 readout shape {self.prefill.output_shape('logits')}")
        self.processor: Qwen3VLImageProcessor | None = None
        self.dynamic_vision_session: HmSession | None = None
        self.load_seconds = time.perf_counter() - start
        logger.info("Loaded %s from %s in %.2fs", self.__class__.__name__, self.model_dir, self.load_seconds)

    def _load_vision(self) -> Qwen3VLImageProcessor:
        """Keep the text path independent of vision assets and install ViT once on first use."""
        if self.processor is not None:
            return self.processor

        start = time.perf_counter()
        dynamic = self.config.get("dynamic_vision")
        if not dynamic or not dynamic["enabled"] or dynamic["family"] != "qwen_vl":
            raise ValueError("This D3 package requires a dynamic Qwen vision graph to accept images")
        processor = Qwen3VLImageProcessor(self.model_dir, self.config)
        if (
            processor.merge_size != self.config["spatial_merge_size"]
            or processor.processor.image_token_id != self.config["image_token_id"]
        ):
            raise ValueError("D3 image processor and graph disagree on merge size or image token ID")
        installed = install_weight_packages(
            self.config, self.model_dir, self.weight_manager, components=("vision_encoder",)
        )
        if installed != ["vision_encoder"]:
            raise ValueError(f"Expected vision_encoder weight package, got {installed}")
        session = self.open_session(
            self.model_dir / dynamic["hmm_vision_path"], ports_path=self.model_dir / self.config["vision_ports_path"]
        )
        session.require_outputs(("image_embeds",))
        self.processor = processor
        self.dynamic_vision_session = session
        elapsed = time.perf_counter() - start
        self.load_seconds += elapsed
        logger.info("Loaded D3 vision encoder in %.2fs", elapsed)
        return processor

    def _encode_images(
        self, paths: Sequence[Path], counts: Sequence[int]
    ) -> tuple[list[torch.Tensor], torch.Tensor, float]:
        """Run each image once. All questions in this request use the same features in input order."""
        processor = self.processor
        session = self.dynamic_vision_session
        if processor is None or session is None:
            raise RuntimeError("D3 vision encoder is not loaded")
        head_dim, aligned_dim = resolve_qwen_vision_head_dims(self.config, model_dir=self.model_dir, session=session)
        grids, features = [], []
        kernel_seconds = 0.0
        for path, count in zip(paths, counts, strict=True):
            with Image.open(path) as source:
                # Match D3 load_image: RGB without EXIF rotation or a fixed-size canvas.
                raw = processor.image_processor(images=source.convert("RGB"), return_tensors="pt")
            grid = tuple(raw["image_grid_thw"][0].tolist())
            pixels = raw["pixel_values"]
            if grid[0] != 1 or pixels.ndim != 2 or pixels.shape[0] != math.prod(grid):
                raise ValueError(f"Unexpected D3 image grid {grid} and pixel shape {tuple(pixels.shape)}")
            inputs, active = build_dynamic_qwen_vision_inputs(
                pixels,
                grid,
                patch_capacity=int(self.config["dynamic_vision"]["patch_capacity"]),
                num_grid_per_side=processor.buckets[0].num_grid_per_side,
                head_dim=head_dim,
                aligned_head_dim=aligned_dim,
                merge_size=processor.merge_size,
            )
            if active != count:
                raise ValueError(f"Expected {count} image tokens, got {active} for grid {grid}")
            image_embeds = run_dynamic_vision(session, inputs, family="qwen_vl", active_tokens=active)["image_embeds"]
            expected = (active, self.embedding_weight.shape[1])
            if image_embeds.shape != expected or not torch.isfinite(image_embeds).all():
                raise ValueError(f"Expected finite image embeddings {expected}, got {tuple(image_embeds.shape)}")
            features.append(image_embeds)
            grids.append(grid)
            kernel_seconds += session.kernel_seconds
            logger.debug("grid=%s image_tokens=%d", grid, active)
        return features, torch.tensor(grids, dtype=torch.long), kernel_seconds

    def _prefill(
        self, token_ids: Sequence[int], features: Sequence[torch.Tensor], image_grid_thw: torch.Tensor | None
    ) -> torch.Tensor:
        length = len(token_ids)
        if not 1 <= length <= self.context_length:
            raise ValueError(f"Expected 1..{self.context_length} tokens, got {length}")
        input_ids = torch.tensor([token_ids], dtype=torch.long)
        hidden = F.embedding(input_ids, self.embedding_weight)
        if features:
            image_token_id = int(self.config["image_token_id"])
            spans = find_image_token_spans(input_ids, image_token_id)
            for (begin, end), embeds in zip(spans, features, strict=True):
                if end - begin != len(embeds):
                    raise ValueError(f"Expected {end - begin} image tokens, got {len(embeds)}")
                hidden[:, begin:end] = embeds
            positions = get_mrope_position_ids(
                input_ids, image_grid_thw, image_token_id, int(self.config["spatial_merge_size"])
            )[:, 0].to(torch.int32)
        else:
            positions = torch.arange(length, dtype=torch.int32).expand(3, -1)
        # Each layer sees the entire active prefix. The graph tiles internally and resets its GDN state.
        padding = self.prefill_length - length
        positions = F.pad(positions, (0, padding))
        inputs = {
            "hidden": F.pad(hidden, (0, 0, 0, padding)),
            "time_position_ids": positions[0],
            "height_position_ids": positions[1],
            "width_position_ids": positions[2],
            "active_tokens": torch.tensor([length], dtype=torch.int32),
            "linear_mask": (torch.arange(self.prefill_length)[None, :] < length).half(),
        }
        logits = self.prefill.run_named(inputs, outputs=("logits",))["logits"]
        return logits[0, 0].float()

    @torch.inference_mode()
    def decide(
        self,
        *,
        state: Any,
        questions: Mapping[str, Any],
        images: Sequence[str | Path] | None = None,
    ) -> tuple[dict[str, Any], dict[str, float]]:
        """Score questions about one state and optional local images, returning the result and timings."""
        if not isinstance(questions, Mapping) or not questions:
            raise ValueError("Expected a nonempty questions mapping")
        if any(not isinstance(key, str) or not key for key in questions):
            raise ValueError("Question IDs must be nonempty strings")
        state = None if state is None else describe(state)
        paths = []
        if images is not None:
            if isinstance(images, (str, bytes)) or not isinstance(images, Sequence):
                raise ValueError("images must be a sequence of local file paths")
            for item in images:
                if not isinstance(item, (str, Path)) or not item:
                    raise ValueError(f"Expected a local image path, got {item!r}")
                path = Path(item).expanduser()
                if not path.is_file():
                    raise FileNotFoundError(f"Image not found: {path}")
                paths.append(path)
        processor = self._load_vision().image_processor if paths else None
        total_start = time.perf_counter()
        counts = []
        if processor is not None:
            # Check the complete prompt length before decoding pixels or invoking the ViT.
            for path in paths:
                with Image.open(path) as source:
                    patches = processor.get_number_of_image_patches(source.height, source.width, {})
                counts.append(patches // processor.merge_size**2)
        visual_tokens = sum(counts)
        features: list[torch.Tensor] = []
        image_grid_thw = None
        vision_seconds = vision_kernel_seconds = 0.0
        answers = {}
        input_tokens = 0
        prefill_seconds = kernel_seconds = 0.0
        for key, raw in questions.items():
            kind = raw.get("type") if isinstance(raw, Mapping) else None
            try:
                question = normalize_question(raw)
                prompt = render(self.tokenizer, state, question, self.codes, image_count=len(paths))
                token_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
                if token_ids.count(self.config["image_token_id"]) != len(paths):
                    raise ValueError("D3 image placeholder count does not match supplied images")
            except ValueError as exc:
                answers[key] = {
                    "type": kind if isinstance(kind, str) else None,
                    "error": "invalid_question",
                    "message": str(exc),
                }
                continue
            length = len(token_ids) - len(paths) + visual_tokens
            if length > self.context_length:
                answers[key] = {
                    "type": kind,
                    "error": "max_length_exceeded",
                    "message": f"Prompt has {length} tokens, maximum is {self.context_length}. Nothing was truncated.",
                }
                continue

            if paths and not features:
                start = time.perf_counter()
                features, image_grid_thw, vision_kernel_seconds = self._encode_images(paths, counts)
                vision_seconds = time.perf_counter() - start
            start = time.perf_counter()
            if paths:
                # The chat template contributes one placeholder per image. Expand in original order.
                image_id = int(self.config["image_token_id"])
                sizes = iter(counts)
                expanded = []
                for token in token_ids:
                    if token == image_id:
                        expanded.extend([token] * next(sizes))
                    else:
                        expanded.append(token)
                token_ids = expanded
            logits = self._prefill(token_ids, features, image_grid_thw)
            prefill_seconds += time.perf_counter() - start
            kernel_seconds += self.prefill.kernel_seconds
            input_tokens += length
            # The readout is indexed by option order, not vocabulary token IDs.
            count = len(question.keys)
            masked = logits.masked_fill(torch.arange(MAX_OPTIONS) >= count, float("-inf"))
            probabilities = torch.softmax(masked / self.temperature, dim=-1)[:count].tolist()
            try:
                answers[key] = answer(question, probabilities)
            except ValueError as exc:
                answers[key] = {"type": question.kind, "error": "invalid_model_output", "message": str(exc)}
            logger.debug("question=%s tokens=%d options=%d", key, length, count)

        result = {
            "model": self.config["model_name"],
            "answers": answers,
            "usage": {"input_tokens": input_tokens, "output_tokens": 0},
        }
        stats = {
            "prefill_seconds": prefill_seconds,
            "kernel_seconds": kernel_seconds,
            "total_seconds": time.perf_counter() - total_start,
        }
        if paths:
            stats.update(
                image_tokens=visual_tokens if features else 0,
                vision_seconds=vision_seconds,
                vision_kernel_seconds=vision_kernel_seconds,
            )
        return result, stats
