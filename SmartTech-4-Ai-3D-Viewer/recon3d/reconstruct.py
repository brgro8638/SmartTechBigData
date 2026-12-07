"""Part b: from 1..N DICOM slices to a 3D model."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu

from .llm.schemas import ReconstructionPlan
from .volume import mask_to_mesh, voxel_volume_ml

MIN_SLICES_FOR_VOLUME = 8


def choose_strategy(n_slices: int) -> str:
    return "llm_plan_marching_cubes" if n_slices >= MIN_SLICES_FOR_VOLUME else "single_image_to_3d"


def otsu_plan(data: np.ndarray) -> ReconstructionPlan:
    """Classical fallback when no LLM is available: Otsu threshold, bright class."""
    sample = data[::2, ::2, ::2]
    t = float(threshold_otsu(sample))
    return ReconstructionPlan(
        target_structure="brightest class (Otsu)",
        threshold_lower=t,
        threshold_upper=float(data.max()) + 1,
        keep="largest_component",
        min_component_ml=0.0,
        smoothing_sigma_vox=1.0,
        expected_shape="unknown",
        rationale="Classical Otsu threshold (no LLM).",
    )


@dataclass
class AutoRecon:
    mask: np.ndarray
    mesh: trimesh.Trimesh
    voxel_ml: float
    mesh_ml: float
    n_components_kept: int


def apply_plan(data: np.ndarray, spacing: tuple[float, float, float], plan: ReconstructionPlan) -> AutoRecon:
    mask = (data >= plan.threshold_lower) & (data <= plan.threshold_upper)
    labels, n = ndi.label(mask, structure=ndi.generate_binary_structure(3, 1))
    kept = 0
    if n:
        sizes = np.bincount(labels.ravel())[1:]
        if plan.keep == "largest_component":
            keep_ids = [int(np.argmax(sizes)) + 1]
        else:
            vox_ml = spacing[0] * spacing[1] * spacing[2] / 1000.0
            keep_ids = [i + 1 for i, s in enumerate(sizes) if s * vox_ml >= plan.min_component_ml]
        mask = np.isin(labels, keep_ids)
        kept = len(keep_ids)
    mesh = mask_to_mesh(mask, spacing, smooth_sigma_vox=plan.smoothing_sigma_vox, step_size=1 if mask.sum() < 2_000_000 else 2)
    return AutoRecon(mask, mesh, voxel_volume_ml(mask, spacing), float(abs(mesh.volume)) / 1000.0 if len(mesh.faces) else 0.0, kept)


def scale_generated_mesh(mesh: trimesh.Trimesh, mask2d: np.ndarray, pixel_mm: tuple[float, float]) -> tuple[trimesh.Trimesh, float]:
    """Give TripoSR's unit-less mesh a physical size."""
    ys, xs = np.nonzero(mask2d)
    extent_mm = max((ys.max() - ys.min() + 1) * pixel_mm[0], (xs.max() - xs.min() + 1) * pixel_mm[1])
    ext = mesh.extents
    s = extent_mm / float(max(ext)) if max(ext) > 0 else 1.0
    out = mesh.copy()
    out.apply_scale(s)
    out.apply_translation(-out.centroid)
    return out, s
