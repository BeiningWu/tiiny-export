"""KnowLine decisions on Qwen3.5 Prefill and optional dynamic image graphs."""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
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
from tiiny_example.jev.knowline_qwen3_5.decision import answer, find_labels, render


logger = get_logger(__name__)


def _load_temperatures(tokenizer_dir: Path) -> dict[str, float]:
    path = tokenizer_dir / "temperatures.json"
    if not path.is_file():
        return {}
    temperatures = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(temperatures, dict):
        raise ValueError(f"Expected a mapping of question types to temperatures in {path}")
    for kind, value in temperatures.items():
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Expected a positive finite temperature for {kind!r} in {path}, got {value!r}")
    return temperatures


class KnowLineModel(SessionOwner):
    """One resident model. Questions run sequentially, each with a fresh cache."""

    def __init__(self, model_dir: str | Path, weight_manager: Any | None = None) -> None:
        with self.loading_sessions(weight_manager):
            self._load_package(model_dir)

    def _load_package(self, model_dir: str | Path) -> None:
        load_start = time.perf_counter()
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.config = config = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.context_length = int(config["context_length"])
        tokenizer_dir = self.model_dir / config["tokenizer_dir"]
        self.temperatures = _load_temperatures(tokenizer_dir)
        self.tokenizer = build_tokenizer_from_dir(tokenizer_dir)
        # The list of valid single-token answers depends only on the package tokenizer.
        self.labels, self.label_ids = find_labels(self.tokenizer)
        self.embedding_weight = load_file(str(self.model_dir / config["embedding_path"]))["weight"].half().contiguous()

        self.dynamic_vision_config = config.get("dynamic_vision")
        self.processor: Qwen3VLImageProcessor | None = None
        self.dynamic_vision_session: HmSession | None = None
        components = ("llm", "vision_encoder") if self.dynamic_vision_config else ("llm",)
        installed = install_weight_packages(config, self.model_dir, self.weight_manager, components=components)
        if set(installed) != set(components):
            raise ValueError(f"Expected weight packages {components}, got {installed}")

        self.prefill = self.open_session(
            self.model_dir / config["prefill_path"], ports_path=self.model_dir / config["prefill_ports_path"]
        )
        self.prefill.require_outputs(("logits",))
        batch, self.prefill_length, width = self.prefill.input_shape("hidden")
        expected_shape = (1, int(config["prefill_length"]), self.embedding_weight.shape[1])
        if (batch, self.prefill_length, width) != expected_shape:
            raise ValueError(f"Expected hidden shape {expected_shape}, got {(batch, self.prefill_length, width)}")

        if self.dynamic_vision_config:
            self.processor = Qwen3VLImageProcessor(self.model_dir, config)
            self.dynamic_vision_session = self.open_session(
                self.model_dir / self.dynamic_vision_config["hmm_vision_path"],
                ports_path=self.model_dir / config["vision_ports_path"],
            )
        self.load_seconds = time.perf_counter() - load_start
        logger.info("Loaded %s from %s in %.2fs", self.__class__.__name__, self.model_dir, self.load_seconds)

    def reset_state(self) -> None:
        """Clear every KV, GDN state and convolution port before an independent question."""
        self.prefill.reset_caches()

    def _encode_images(self, paths: Sequence[Path], stats: dict[str, float]) -> tuple[list[torch.Tensor], torch.Tensor]:
        if self.processor is None or self.dynamic_vision_session is None:
            raise ValueError("This package has no vision graph")
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(f"Image not found: {path}")
        start = time.perf_counter()
        head_dim, aligned_dim = resolve_qwen_vision_head_dims(
            self.config, model_dir=self.model_dir, session=self.dynamic_vision_session
        )
        grids, features = [], []
        for path in paths:
            with Image.open(path) as source:
                image = self.processor.prepare_image(ImageOps.exif_transpose(source))
            # Dynamic ViT takes the compact logical image, without the square canvas padding.
            raw = self.processor.image_processor(images=image.resized_image, do_resize=False, return_tensors="pt")
            grid_thw = tuple(raw["image_grid_thw"][0].tolist())
            if grid_thw != image.grid_thw:
                raise ValueError(f"Expected logical grid {image.grid_thw}, got {grid_thw}")
            inputs, active_tokens = build_dynamic_qwen_vision_inputs(
                raw["pixel_values"],
                grid_thw,
                patch_capacity=int(self.dynamic_vision_config["patch_capacity"]),
                num_grid_per_side=image.bucket.num_grid_per_side,
                head_dim=head_dim,
                aligned_head_dim=aligned_dim,
                merge_size=int(self.config["spatial_merge_size"]),
            )
            image_embeds = run_dynamic_vision(
                self.dynamic_vision_session, inputs, family="qwen_vl", active_tokens=active_tokens
            )["image_embeds"]
            expected_shape = (image.image_tokens, self.embedding_weight.shape[1])
            if image_embeds.shape != expected_shape or not torch.isfinite(image_embeds).all():
                raise ValueError(f"Expected finite image embeddings {expected_shape}, got {tuple(image_embeds.shape)}")
            features.append(image_embeds)
            grids.append(grid_thw)
            stats["vision_kernel_seconds"] += self.dynamic_vision_session.kernel_seconds
            stats["image_tokens"] += active_tokens
            logger.debug("grid=%s image_tokens=%d", grid_thw, active_tokens)
        stats["vision_seconds"] = time.perf_counter() - start
        return features, torch.tensor(grids, dtype=torch.long)

    def _prepare_inputs(
        self,
        text: str,
        features: list[torch.Tensor],
        image_grid_thw: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        image_token_id = int(self.config["image_token_id"])
        if tokens.count(image_token_id) != len(features):
            raise ValueError("Image placeholders must match the supplied images")
        input_length = len(tokens) + sum(len(feature) - 1 for feature in features)
        if not 1 <= input_length <= self.context_length:
            raise ValueError(f"Expected 1..{self.context_length} tokens, got {input_length}")
        # The official prompt already ends in Answer:. Expand placeholders without applying another template.
        if features:
            sizes = iter(len(feature) for feature in features)
            expanded = []
            for token in tokens:
                if token == image_token_id:
                    expanded.extend([token] * next(sizes))
                else:
                    expanded.append(token)
            tokens = expanded
        input_ids = torch.tensor([tokens], dtype=torch.long)
        embeddings = F.embedding(input_ids, self.embedding_weight)
        if features:
            spans = find_image_token_spans(input_ids, image_token_id)
            for (begin, end), image_embeds in zip(spans, features, strict=True):
                if end - begin != len(image_embeds):
                    raise ValueError(f"Expected {end - begin} image tokens, got {len(image_embeds)}")
                embeddings[:, begin:end] = image_embeds
            position_ids = get_mrope_position_ids(
                input_ids, image_grid_thw, image_token_id, int(self.config["spatial_merge_size"])
            ).to(torch.int32)
        else:
            position_ids = torch.arange(input_length, dtype=torch.int32).expand(3, 1, -1)
        return embeddings, position_ids

    def _score(
        self, embeddings: torch.Tensor, position_ids: torch.Tensor, option_count: int, stats: dict[str, float]
    ) -> list[float]:
        input_length = embeddings.shape[1]
        score_start = time.perf_counter()
        self.reset_state()
        token_offsets = torch.arange(self.prefill_length)[None, :]
        start = time.perf_counter()
        logits = None
        for past_length in range(0, input_length, self.prefill_length):
            chunk = embeddings[:, past_length : past_length + self.prefill_length]
            current_length = chunk.shape[1]
            pad = self.prefill_length - current_length
            positions = F.pad(position_ids[:, :, past_length : past_length + current_length], (0, pad))
            inputs = {
                "hidden": F.pad(chunk, (0, 0, 0, pad)),
                "time_position_ids": positions[0, 0],
                "height_position_ids": positions[1, 0],
                "width_position_ids": positions[2, 0],
                "valid": torch.tensor([past_length], dtype=torch.int32),
                "current": torch.tensor([current_length], dtype=torch.int32),
                "linear_mask": (token_offsets < current_length).half(),
            }
            last = past_length + current_length == input_length
            result = self.prefill.run_named(inputs, outputs=("logits",) if last else ())
            stats["kernel_seconds"] += self.prefill.kernel_seconds
            stats["chunks"] += 1
            if last:
                logits = result["logits"]
        stats["prefill_seconds"] += time.perf_counter() - start
        if logits is None:
            raise RuntimeError("Prefill produced no logits")
        logits = logits.reshape(-1).float()
        if logits.numel() != self.embedding_weight.shape[0] or not torch.isfinite(logits).all():
            raise ValueError("Expected one finite logit per vocabulary entry at the last valid token")
        scores = logits.log_softmax(-1)[self.label_ids[:option_count]].tolist()
        stats["score_seconds"] += time.perf_counter() - score_start
        return scores

    @torch.inference_mode()
    def decide(
        self,
        request: Mapping[str, Any],
        *,
        image_dir: str | Path = ".",
        image_paths: Sequence[str | Path] | None = None,
        read_twice: bool = False,
    ) -> tuple[dict[str, Any], dict[str, float]]:
        """Evaluate a KnowLine request and return answers, usage and separate timing statistics."""
        total_start = time.perf_counter()
        if not isinstance(request, Mapping) or "state" not in request or "questions" not in request:
            raise ValueError("Expected a KnowLine request with state and questions")
        questions = request["questions"]
        prompts, media = render(self.tokenizer, request["state"], questions, self.labels, read_twice=read_twice)
        if image_paths is not None and len(image_paths) != len(media):
            raise ValueError(f"Expected {len(media)} images, got {len(image_paths)}")
        stats: dict[str, float] = defaultdict(float)
        features: list[torch.Tensor] = []
        image_grid_thw = None
        if media:
            paths = (
                [Path(path).expanduser() for path in image_paths]
                if image_paths is not None
                else [Path(image_dir) / Path(path).expanduser() for path in media]
            )
            features, image_grid_thw = self._encode_images(paths, stats)

        answers = {}
        input_tokens = 0
        for question_id, (text, keys) in prompts.items():
            embeddings, position_ids = self._prepare_inputs(text, features, image_grid_thw)
            scores = self._score(embeddings, position_ids, len(keys), stats)
            question = questions[question_id]
            temperature = self.temperatures.get(question["type"], 1.0)
            answers[question_id] = answer(question, keys, scores, temperature=temperature)
            input_tokens += embeddings.shape[1]
        usage = {"input_tokens": input_tokens, "output_tokens": len(answers)}
        stats["prefill_tps"] = input_tokens / stats["prefill_seconds"]
        stats["total_seconds"] = time.perf_counter() - total_start
        return {"answers": answers, "usage": usage}, dict(stats)
