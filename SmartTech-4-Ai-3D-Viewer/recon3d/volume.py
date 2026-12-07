"""Two independent volume estimates for a binary 3D mask, plus mesh export."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh
from scipy import ndimage as ndi
from skimage import measure


@dataclass
class VolumeResult:
    voxel_ml: float
    mesh_ml: float
    n_voxels: int
    watertight: bool

    @property
    def diff_ml(self) -> float:
        return self.mesh_ml - self.voxel_ml

    @property
    def diff_pct(self) -> float:
        return 100.0 * self.diff_ml / self.voxel_ml if self.voxel_ml else 0.0


def voxel_volume_ml(mask: np.ndarray, spacing: tuple[float, float, float]) -> float:
    """mm^3 -> ml: 1 ml = 1 cm^3 = 1000 mm^3."""
    dz, dy, dx = spacing
    return float(np.count_nonzero(mask)) * dz * dy * dx / 1000.0


def mask_to_mesh(
    mask: np.ndarray,
    spacing: tuple[float, float, float],
    smooth_sigma_vox: float = 0.0,
    step_size: int = 1,
) -> trimesh.Trimesh:
    """Marching cubes on a (optionally Gaussian-smoothed) binary mask."""
    if not mask.any():
        return trimesh.Trimesh()
    # crop to the bounding box first: marching cubes cost scales with grid size
    zz, yy, xx = np.nonzero(mask)
    lo = np.array([zz.min(), yy.min(), xx.min()])
    hi = np.array([zz.max(), yy.max(), xx.max()]) + 1
    crop = mask[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]
    field = np.pad(crop.astype(np.float32), 2)  # zero border -> closed surface
    if smooth_sigma_vox > 0:
        field = ndi.gaussian_filter(field, smooth_sigma_vox)
    verts, faces, _, _ = measure.marching_cubes(field, level=0.5, spacing=spacing, step_size=step_size)
    offset = (lo - 2) * np.asarray(spacing)
    verts = verts + offset
    mesh = trimesh.Trimesh(vertices=verts[:, ::-1], faces=faces[:, ::-1], process=True)
    # marching_cubes may orient faces inward depending on axis flips; make volume positive
    if mesh.volume < 0:
        mesh.invert()
    return mesh


def mesh_volume_ml(mesh: trimesh.Trimesh) -> float:
    """Divergence-theorem volume (signed tetrahedra) in ml."""
    if len(mesh.faces) == 0:
        return 0.0
    return float(abs(mesh.volume)) / 1000.0


def compute_volumes(mask: np.ndarray, spacing: tuple[float, float, float]) -> VolumeResult:
    mesh = mask_to_mesh(mask, spacing)
    return VolumeResult(
        voxel_ml=voxel_volume_ml(mask, spacing),
        mesh_ml=mesh_volume_ml(mesh),
        n_voxels=int(np.count_nonzero(mask)),
        watertight=bool(mesh.is_watertight) if len(mesh.faces) else False,
    )


def export_mesh(mesh: trimesh.Trimesh, path: Path) -> Path:
    """Write .stl or .obj (format chosen from the suffix)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(path)
    return path


def mesh_bytes(mesh: trimesh.Trimesh, file_type: str) -> bytes:
    """Serialised mesh for Streamlit download buttons (no temp file needed)."""
    data = mesh.export(file_type=file_type)
    return data if isinstance(data, bytes) else data.encode()
