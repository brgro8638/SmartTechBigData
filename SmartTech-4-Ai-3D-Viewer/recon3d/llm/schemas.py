"""Pydantic schemas for everything the LLM must return."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class Issue(BaseModel):
    kind: Literal["leak", "under_segmentation", "noise", "boundary", "other"]
    slices: list[int] = Field(description="Native slice numbers (as labelled in the images) where the issue is visible")
    description: str


class SegmentationAssessment(BaseModel):
    """Vision-LLM review of a segmentation (part a)."""

    observations: str = Field(description="What you see in the images and automatic checks, before judging")
    structure_identified: str = Field(description="What anatomical structure the mask most likely covers")
    quality: Literal["good", "acceptable", "poor"]
    issues: list[Issue]
    suggested_lower: float = Field(description="Suggested lower bound of the intensity interval")
    suggested_upper: float = Field(description="Suggested upper bound of the intensity interval")
    range_rationale: str
    volume_plausibility: Literal["plausible", "too_small", "too_large", "uncertain"]
    typical_volume_ml_low: float
    typical_volume_ml_high: float
    volume_report: str = Field(description="Two to four sentences, like a radiology report line")
    confidence: Literal["low", "medium", "high"]

    @model_validator(mode="after")
    def _ordered(self) -> "SegmentationAssessment":
        if self.suggested_lower >= self.suggested_upper:
            raise ValueError("suggested_lower must be smaller than suggested_upper")
        if self.typical_volume_ml_low > self.typical_volume_ml_high:
            raise ValueError("typical_volume_ml_low must not exceed typical_volume_ml_high")
        return self


class ReconstructionPlan(BaseModel):
    """LLM-chosen parameters for automatic reconstruction from many slices (part b)."""

    target_structure: str
    threshold_lower: float
    threshold_upper: float
    keep: Literal["largest_component", "all_components"]
    min_component_ml: float = Field(description="Discard connected components smaller than this (ml)")
    smoothing_sigma_vox: float = Field(description="Gaussian smoothing before marching cubes, 0 to 2 voxels")
    expected_shape: str
    rationale: str

    @model_validator(mode="after")
    def _sane(self) -> "ReconstructionPlan":
        if self.threshold_lower >= self.threshold_upper:
            raise ValueError("threshold_lower must be smaller than threshold_upper")
        self.smoothing_sigma_vox = float(min(max(self.smoothing_sigma_vox, 0.0), 2.0))
        self.min_component_ml = float(max(self.min_component_ml, 0.0))
        return self


_DROP_KEYS = {"title", "default", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "minItems", "maxItems"}


def strict_json_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Pydantic schema -> self-contained strict schema accepted by both backends."""
    raw = model.model_json_schema()
    defs = raw.pop("$defs", {})

    def fix(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                return fix(defs[node["$ref"].split("/")[-1]])
            out = {k: fix(v) for k, v in node.items() if k not in _DROP_KEYS}
            if out.get("type") == "object" and "properties" in out:
                out["additionalProperties"] = False
                out["required"] = list(out["properties"].keys())
            return out
        if isinstance(node, list):
            return [fix(v) for v in node]
        return node

    return fix(raw)
