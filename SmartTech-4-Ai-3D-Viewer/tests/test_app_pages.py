"""Headless smoke tests of the Streamlit pages (streamlit.testing.AppTest)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from recon3d.dicom_io import load_folder
from recon3d.phantom import PhantomSpec, ensure_phantom

APP = Path(__file__).resolve().parent.parent / "app"
sys.path.insert(0, str(APP))  # pages import ui_common from the app folder


@pytest.fixture(scope="module")
def vol():
    return load_folder(ensure_phantom())


def seed_of(v):
    c = PhantomSpec().sphere_center_mm
    return tuple(int(a / s) for a, s in zip(c, v.spacing))


def page(name: str) -> AppTest:
    return AppTest.from_file(str(APP / name), default_timeout=120)


def test_home_renders():
    at = page("Home.py").run()
    assert not at.exception
    assert any("Load series" in b.label for b in at.button)


def test_segmentation_page_runs_3d_growing(vol):
    at = page("pages/1_Segment_and_Measure.py")
    at.session_state["vol"] = vol
    at.session_state["seed"] = seed_of(vol)
    at.session_state["seg_range_pending"] = (200.0, 1000.0)
    at.run()
    assert not at.exception
    next(b for b in at.button if b.label.startswith("Run region growing")).click().run()
    assert not at.exception
    seg = at.session_state["seg"]
    assert seg["mode"] == "3D" and seg["mask"].any()
    assert any("marching-cubes" in str(t.value) for t in at.table)


@pytest.mark.parametrize("name", ["pages/2_SAM2_Segmentation.py", "pages/3_LLM_Assistant.py", "pages/4_Auto_3D_Model.py"])
def test_ai_pages_render_without_running_models(vol, name):
    from recon3d.segmentation import Cleanup, segment

    at = page(name)
    s = seed_of(vol)
    at.session_state["vol"] = vol
    at.session_state["seed"] = s
    mask = segment(vol.data, s, 200, 3000, 6, vol.spacing, Cleanup())
    at.session_state["seg"] = dict(mask=mask, mode="3D", axis=0, params=dict(lo=200, hi=3000), seconds=0.1)
    at.run()
    assert not at.exception


def test_partb_single_slice_path_renders(vol):
    at = page("pages/4_Auto_3D_Model.py")
    at.session_state["vol"] = vol
    at.session_state["seed"] = seed_of(vol)
    at.run()
    at.slider[0].set_value(1).run()  # N = 1 -> image-to-3D strategy
    assert not at.exception
    assert any("TripoSR" in b.label for b in at.button)
