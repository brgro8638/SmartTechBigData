"""Classical, interactive segmentation: seeded region growing + morphology."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

CONNECTIVITY_RANK = {4: 1, 8: 2, 6: 1, 18: 2, 26: 3}


def structure_for(connectivity: int, ndim: int) -> np.ndarray:
    """scipy structuring element for 4/8 (2D) or 6/18/26 (3D) connectivity."""
    rank = CONNECTIVITY_RANK[connectivity]
    if (ndim == 2 and connectivity not in (4, 8)) or (ndim == 3 and connectivity not in (6, 18, 26)):
        raise ValueError(f"connectivity {connectivity} invalid for {ndim}D")
    return ndi.generate_binary_structure(ndim, rank)


def ball(radius_vox: tuple[int, ...]) -> np.ndarray:
    """Ellipsoidal structuring element given a radius per axis in voxels."""
    r = [max(int(v), 0) for v in radius_vox]
    grids = np.ogrid[tuple(slice(-v, v + 1) for v in r)]
    dist = sum((g / max(v, 1e-9)) ** 2 if v > 0 else (g * 0.0) for g, v in zip(grids, r))
    return dist <= 1.0


def radius_mm_to_vox(radius_mm: float, spacing: tuple[float, ...]) -> tuple[int, ...]:
    return tuple(int(round(radius_mm / s)) for s in spacing)


def keep_component(mask: np.ndarray, seed: tuple[int, ...], structure: np.ndarray) -> np.ndarray:
    """Keep only the connected component containing ``seed``."""
    labels, n = ndi.label(mask, structure=structure)
    if n == 0:
        return np.zeros_like(mask, dtype=bool)
    lab = labels[seed]
    if lab == 0:
        # distance transform of "not labelled" gives, for the seed, the nearest labelled voxel
        _, idx = ndi.distance_transform_edt(labels == 0, return_indices=True)
        nearest = tuple(int(i[seed]) for i in idx)
        lab = labels[nearest]
    return labels == lab


def region_grow(
    image: np.ndarray,
    seed: tuple[int, ...],
    lo: float,
    hi: float,
    connectivity: int,
    z_range: tuple[int, int] | None = None,
) -> np.ndarray:
    """Seeded region growing on a 2D slice or 3D volume (threshold + seed component)."""
    inside = (image >= lo) & (image <= hi)
    if image.ndim == 3 and z_range is not None:
        z0, z1 = z_range
        inside[: max(z0, 0)] = False
        inside[z1 + 1 :] = False
    if not inside[seed]:
        return np.zeros(image.shape, dtype=bool)
    return keep_component(inside, seed, structure_for(connectivity, image.ndim))


def region_grow_bfs_2d(image: np.ndarray, seed: tuple[int, int], lo: float, hi: float, connectivity: int = 4) -> np.ndarray:
    """Textbook breadth-first region growing (2D) - slow but shows the algorithm."""
    h, w = image.shape
    if connectivity == 4:
        offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    else:
        offsets = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)]
    out = np.zeros((h, w), dtype=bool)
    if not (lo <= image[seed] <= hi):
        return out
    queue = deque([seed])
    out[seed] = True
    while queue:
        y, x = queue.popleft()
        for dy, dx in offsets:
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and not out[ny, nx] and lo <= image[ny, nx] <= hi:
                out[ny, nx] = True
                queue.append((ny, nx))
    return out


@dataclass
class Cleanup:
    """Morphological post-processing parameters (radii in mm so they respect spacing)."""

    opening_mm: float = 0.0
    closing_mm: float = 0.0
    fill_holes: bool = True


def morphological_cleanup(
    mask: np.ndarray,
    seed: tuple[int, ...],
    spacing: tuple[float, ...],
    params: Cleanup,
    connectivity: int,
) -> np.ndarray:
    """Opening -> keep seed component -> closing -> hole filling."""
    out = mask.copy()
    structure = structure_for(connectivity, mask.ndim)
    if params.opening_mm > 0:
        se = ball(radius_mm_to_vox(params.opening_mm, spacing))
        if se.sum() > 1:
            out = ndi.binary_opening(out, structure=se)
            out = keep_component(out, seed, structure) if out.any() else out
    if params.closing_mm > 0:
        se = ball(radius_mm_to_vox(params.closing_mm, spacing))
        if se.sum() > 1:
            # pad so closing does not glue to the image border
            pad = max(se.shape) // 2 + 1
            out = ndi.binary_closing(np.pad(out, pad), structure=se)[tuple(slice(pad, -pad) for _ in out.shape)]
    if params.fill_holes:
        out = ndi.binary_fill_holes(out)
        if out.ndim == 3:
            for k in range(out.shape[0]):
                if out[k].any():
                    out[k] = ndi.binary_fill_holes(out[k])
    return out


def suggest_range(
    image: np.ndarray,
    seed: tuple[int, ...],
    spacing: tuple[float, ...] | None = None,
    radius_mm: float = 2.0,
    k: float = 2.5,
    iterations: int = 3,
) -> tuple[float, float]:
    """Classical (non-AI) interval from seed statistics: *confidence-connected* growing."""
    if spacing is None:
        spacing = (1.0,) * image.ndim
    radius = [0 if s > radius_mm else max(int(round(radius_mm / s)), 1) for s in spacing]
    sl = tuple(slice(max(c - r, 0), c + r + 1) for c, r in zip(seed, radius))
    patch = image[sl].astype(np.float32)
    m, sd = float(patch.mean()), max(float(patch.std()), 1.0)
    seed_val = float(image[seed])
    lo, hi = min(m - k * sd, seed_val), max(m + k * sd, seed_val)
    conn = 6 if image.ndim == 3 else 4
    prev_n = None
    for _ in range(iterations):
        grown = region_grow(image, seed, lo, hi, conn)
        n = int(grown.sum())
        # stop if the region leaks into the background; its statistics would describe the background
        if n < 10 or n > 0.02 * image.size or (prev_n is not None and n > 10 * prev_n):
            if prev_n is None and n > 0.02 * image.size:
                # even the first interval leaks: tighten around the seed instead
                lo, hi = min(seed_val - 0.5 * k * sd, seed_val), max(seed_val + 0.5 * k * sd, seed_val)
            break
        prev_n = n
        vals = image[grown].astype(np.float32)
        m, sd = float(vals.mean()), max(float(vals.std()), 1.0)
        lo, hi = min(m - k * sd, seed_val), max(m + k * sd, seed_val)
    return lo, hi


def segment(
    image: np.ndarray,
    seed: tuple[int, ...],
    lo: float,
    hi: float,
    connectivity: int,
    spacing: tuple[float, ...],
    cleanup: Cleanup,
    z_range: tuple[int, int] | None = None,
) -> np.ndarray:
    """Full classical pipeline used by the app: grow, then clean up."""
    grown = region_grow(image, seed, lo, hi, connectivity, z_range)
    if not grown.any():
        return grown
    return morphological_cleanup(grown, seed, spacing, cleanup, connectivity)
