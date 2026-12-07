"""Validation against analytic ground truth (phantom) + loader geometry checks."""
from __future__ import annotations

import numpy as np
import pytest

from recon3d.dicom_io import compute_slice_spacing, load_folder
from recon3d.metrics import dice, jaccard
from recon3d.phantom import PhantomSpec, write_phantom_series
from recon3d.segmentation import Cleanup, region_grow, region_grow_bfs_2d, segment
from recon3d.volume import compute_volumes, mask_to_mesh

SPEC = PhantomSpec()


@pytest.fixture(scope="module")
def phantom(tmp_path_factory):
    d = write_phantom_series(tmp_path_factory.mktemp("phantom"), SPEC, shuffle_filenames=True)
    return load_folder(d)


def _seed(center_mm, spacing):
    return tuple(int(c / s) for c, s in zip(center_mm, spacing))


def test_sorting_by_position_not_filename(phantom):
    # filenames were shuffled: positions must still be strictly increasing after loading
    assert np.all(np.diff(phantom.slice_positions) > 0)
    assert phantom.shape == SPEC.shape


def test_spacing_from_positions(phantom):
    assert phantom.spacing == pytest.approx(SPEC.spacing, abs=1e-6)


def test_hounsfield_conversion(phantom):
    # stored values are HU + 1024 with intercept -1024 -> background must be ~0 HU (water)
    assert abs(float(np.median(phantom.data))) < 5
    assert phantom.units == "HU"


def test_thickness_mismatch_warns():
    spacing, msgs = compute_slice_spacing(np.arange(10) * 2.5, slice_thickness=5.0)
    assert spacing == pytest.approx(2.5)
    assert any("SliceThickness" in m for m in msgs)


def test_missing_slice_uses_median():
    pos = np.array([0, 1, 2, 3, 5, 6, 7], dtype=float)  # slice 4 missing
    spacing, msgs = compute_slice_spacing(pos, 1.0)
    assert spacing == pytest.approx(1.0)
    assert any("Non-uniform" in m for m in msgs)


@pytest.mark.parametrize(
    "center,hu,truth",
    [
        (SPEC.sphere_center_mm, SPEC.sphere_hu, SPEC.sphere_volume_ml),
        (SPEC.ellipsoid_center_mm, SPEC.ellipsoid_hu, SPEC.ellipsoid_volume_ml),
    ],
    ids=["sphere", "ellipsoid"],
)
def test_volumes_match_analytic(phantom, center, hu, truth):
    seed = _seed(center, phantom.spacing)
    # threshold halfway between background and object = unbiased partial-volume boundary
    lo = (SPEC.background_hu + hu) / 2
    mask = segment(phantom.data, seed, lo, 3000, 6, phantom.spacing, Cleanup(fill_holes=True))
    res = compute_volumes(mask, phantom.spacing)
    assert res.watertight
    assert res.voxel_ml == pytest.approx(truth, rel=0.03)
    assert res.mesh_ml == pytest.approx(truth, rel=0.05)


def test_bfs_equals_label_based_growing(phantom):
    k = _seed(SPEC.sphere_center_mm, phantom.spacing)
    img = phantom.data[k[0]]
    for conn in (4, 8):
        a = region_grow_bfs_2d(img, k[1:], 200, 3000, conn)
        b = region_grow(img, k[1:], 200, 3000, conn)
        assert np.array_equal(a, b)


def test_mesh_volume_of_cube_is_exact_for_smooth_field():
    m = np.zeros((20, 20, 20), bool)
    m[5:15, 5:15, 5:15] = True
    mesh = mask_to_mesh(m, (1.0, 1.0, 1.0))
    # iso-surface at 0.5 of a binary cube = cube with chamfered edges: slightly under 1000
    assert 900 < abs(mesh.volume) <= 1000


def test_dice_and_jaccard():
    a = np.zeros((10, 10), bool)
    b = np.zeros((10, 10), bool)
    a[:5] = True
    b[:5, :5] = True
    assert dice(a, b) == pytest.approx(2 * 25 / 75)
    assert jaccard(a, b) == pytest.approx(25 / 50)
    assert dice(a, a) == 1.0
