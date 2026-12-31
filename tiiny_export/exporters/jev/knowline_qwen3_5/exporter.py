"""Component-pipeline exporter for KnowLine vision and prefill scoring."""

from __future__ import annotations

from typing import Any

from tiiny_export.exporters.common.component_spec import ArtifactRegistry, ComponentSpec, CraftBuildGroup, CraftBundle
from tiiny_export.exporters.common.text_exporter import BaseTextLLMExporter

from .config_builder import KnowLineConfigBuilder
from .specs import MODELS


class KnowLineExporter(BaseTextLLMExporter):
    pipeline_kind = "VLM"
    model_configs = MODELS

    def __init__(
        self,
        model_type: str,
        *,
        project_root: str,
        work_dir: str,
        output_dir: str,
        model_dir: str | None = None,
        int8: bool = False,
        quant_groups: dict | None = None,
    ) -> None:
        super().__init__(
            model_type,
            config=self.model_configs[model_type],
            project_root=project_root,
            work_dir=work_dir,
            output_dir=output_dir,
            model_dir=model_dir,
            int8=int8,
            quant_groups=quant_groups,
        )

    def _build_component_specs(self) -> list[ComponentSpec]:
        from .craft.specs import build_component_specs

        return build_component_specs(self.config)

    def _build_craft_groups(self) -> list[CraftBuildGroup]:
        from .craft.specs import build_groups

        return build_groups(
            self.config,
            export_fn=self._export_craft_component,
            vision_export_fn=self._export_craft_vision_component,
            int8=self.int8,
            quant_groups=self.quant_groups,
        )

    def _export_craft_component(self, **params: Any) -> CraftBundle:
        from .craft.export import export_craft_bundle

        return export_craft_bundle(**params)

    def _export_craft_vision_component(self, **params: Any) -> CraftBundle:
        from .craft.export import export_vision_craft_bundle

        return export_vision_craft_bundle(**params)

    def _copy_tokenizer(self) -> None:
        from .assets import copy_runtime_assets

        copy_runtime_assets(model_dir=self.model_dir, output_dir=self.hmm_target_dir, model_name=self.model_name)

    def _validate_required_artifacts(self) -> None:
        super()._validate_required_artifacts()
        llm = self.artifact_registry.get_craft_component("llm")
        embedding_path = self.config.embeddings["token_embedding.safetensors"]
        if llm is None or not llm["assets"].get(embedding_path):
            raise RuntimeError(f"Missing Craft llm asset: {embedding_path}")

    def _build_config(self, registry: ArtifactRegistry) -> dict[str, Any]:
        return KnowLineConfigBuilder(
            model_name=self.model_name,
            model_dir=self.model_dir,
            cfg=self.config,
            output_dir=self.hmm_target_dir,
        ).build(artifact_registry=registry)


def create_exporter(model_type: str, **kwargs: Any) -> KnowLineExporter:
    return KnowLineExporter(model_type, **kwargs)
