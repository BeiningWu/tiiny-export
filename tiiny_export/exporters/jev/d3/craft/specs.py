"""SDK-free component and build-group declarations for D3."""

from __future__ import annotations

from collections.abc import Callable

from tiiny_export.core.quantization import resolve_weight_groups
from tiiny_export.exporters.common.component_spec import BucketSpec, ComponentSpec, CraftBuildGroup
from tiiny_export.exporters.common.craft_vision_specs import build_qwen_vision_group, dynamic_vision_component_spec

from ..specs import MERGE_SIZE, PATCH_SIZE, D3Config


def build_component_specs(cfg: D3Config) -> list[ComponentSpec]:
    (capacity,) = cfg.input_sequence_lengths
    return [
        dynamic_vision_component_spec(),
        ComponentSpec(name="llm", kind="craft", export_fn=None, buckets=(BucketSpec(key=capacity),)),
    ]


def build_groups(
    cfg: D3Config,
    *,
    export_fn: Callable,
    vision_export_fn: Callable,
    int8: bool = False,
    quant_groups: dict | None = None,
) -> list[CraftBuildGroup]:
    text_groups = dict(quant_groups or {})
    vision_groups = {}
    if "vision" in text_groups:
        vision_groups = resolve_weight_groups({"vision": text_groups.pop("vision")}, allowed=("vision",))
        if vision_groups["vision"] not in (4, 8):
            raise ValueError("D3 vision weights must be 4 or 8 bits")
    return [
        build_qwen_vision_group(
            image_sizes=cfg.image_sizes,
            patch_size=PATCH_SIZE,
            merge_size=MERGE_SIZE,
            expected_num_layers=cfg.vision_layers,
            export_fn=vision_export_fn,
            # An explicit vision group takes precedence over the global weight setting.
            int8=int8 and not vision_groups,
            quant_groups=vision_groups or None,
        ),
        CraftBuildGroup(
            name="llm",
            components=("llm",),
            export_fn=export_fn,
            params=dict(
                context_length=cfg.context_length,
                input_sequence_lengths=cfg.input_sequence_lengths,
                prefill_window=cfg.prefill_window,
                cache_hmfp=True,
                expected_num_layers=cfg.llm_layers,
                int8=int8,
                quant_groups=text_groups or None,
            ),
            checkpoint_configs=("config.json", "decision_config.json"),
        ),
    ]
