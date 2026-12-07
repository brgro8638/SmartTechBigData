"""Tests for the AI plumbing that do NOT need a model: schemas, retry logic, part b pipeline."""
from __future__ import annotations

import json

import numpy as np
import pytest
from pydantic import ValidationError

from recon3d.dicom_io import load_folder
from recon3d.llm.assistant import call_validated, intensity_stats, key_slices
from recon3d.llm.backends import LLMBackend, LLMReply
from recon3d.llm.schemas import ReconstructionPlan, SegmentationAssessment, strict_json_schema
from recon3d.phantom import PhantomSpec, write_phantom_series
from recon3d.reconstruct import apply_plan, choose_strategy, otsu_plan, scale_generated_mesh
from recon3d.triposr_runner import composite_on_grey, prepare_rgba

GOOD = {
    "observations": "o",
    "structure_identified": "sphere",
    "quality": "good",
    "issues": [{"kind": "leak", "slices": [3, 4], "description": "x"}],
    "suggested_lower": 200,
    "suggested_upper": 3000,
    "range_rationale": "r",
    "volume_plausibility": "plausible",
    "typical_volume_ml_low": 30,
    "typical_volume_ml_high": 40,
    "volume_report": "ok",
    "confidence": "high",
}


class FakeBackend(LLMBackend):
    """Returns scripted answers so the retry path can be tested deterministically."""

    name, is_local, model = "fake", True, "fake"

    def __init__(self, answers):
        self.answers = list(answers)
        self.prompts = []

    def available(self):
        return True, "fake"

    def complete_json(self, system, text, images, schema):
        self.prompts.append(text)
        return LLMReply(self.answers.pop(0), 0.0, "fake", "fake")


def test_strict_schema_is_closed_and_inlined():
    s = strict_json_schema(SegmentationAssessment)
    assert "$defs" not in json.dumps(s)
    assert s["additionalProperties"] is False
    assert set(s["required"]) == set(s["properties"])
    assert s["properties"]["issues"]["items"]["additionalProperties"] is False


def test_semantic_validation_rejects_inverted_range():
    with pytest.raises(ValidationError):
        SegmentationAssessment.model_validate({**GOOD, "suggested_lower": 5000})


def test_retry_once_then_success():
    fb = FakeBackend(["not json", json.dumps(GOOD)])
    res = call_validated(fb, "sys", "prompt", [], SegmentationAssessment)
    assert res.parsed is not None and res.retried
    assert "invalid" in fb.prompts[1].lower()  # error was fed back


def test_retry_gives_up_after_second_failure():
    fb = FakeBackend(["{}", "{}"])
    res = call_validated(fb, "sys", "prompt", [], SegmentationAssessment)
    assert res.parsed is None and res.error


@pytest.fixture(scope="module")
def phantom(tmp_path_factory):
    return load_folder(write_phantom_series(tmp_path_factory.mktemp("ph"), PhantomSpec()))


def test_llm_inputs_from_mask(phantom):
    mask = phantom.data > 200
    ks = key_slices(mask)
    assert all(mask[k].any() for k in ks)
    st = intensity_stats(phantom.data, mask)
    assert st["inside_mask_percentiles_5_25_50_75_95"][2] > st["shell_outside_mask_percentiles_5_25_50_75_95"][2]


def test_strategy_switch():
    assert choose_strategy(1) == "single_image_to_3d"
    assert choose_strategy(40) == "llm_plan_marching_cubes"


def test_apply_plan_recovers_sphere(phantom):
    spec = PhantomSpec()
    plan = ReconstructionPlan(
        target_structure="sphere", threshold_lower=240, threshold_upper=3000, keep="largest_component",
        min_component_ml=0, smoothing_sigma_vox=0, expected_shape="sphere", rationale="test",
    )
    rec = apply_plan(phantom.data, phantom.spacing, plan)
    assert rec.voxel_ml == pytest.approx(spec.sphere_volume_ml, rel=0.05)
    assert otsu_plan(phantom.data).threshold_lower < 240


def test_triposr_input_image_and_scaling(phantom):
    import trimesh

    m2 = phantom.data[24] > 200
    rgba = prepare_rgba(np.full(m2.shape, 128, np.uint8), m2)
    assert rgba.size == (512, 512) and np.asarray(rgba)[..., 3].max() == 255
    assert composite_on_grey(rgba).mode == "RGB"
    unit = trimesh.creation.icosphere(radius=0.5)
    scaled, s = scale_generated_mesh(unit, m2, phantom.spacing[1:])
    assert max(scaled.extents) == pytest.approx(m2.any(0).sum() * phantom.spacing[2], rel=0.1)
