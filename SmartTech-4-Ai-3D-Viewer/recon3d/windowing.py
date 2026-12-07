"""Window/level display mapping and overlay rendering."""
from __future__ import annotations

import numpy as np
from PIL import Image

# (level, width) in HU. Standard radiology presets.
CT_PRESETS: dict[str, tuple[float, float]] = {
    "Soft tissue": (40, 400),
    "Bone": (400, 1800),
    "Lung": (-600, 1500),
    "Brain": (40, 80),
}


def auto_window(volume: np.ndarray, lo_pct: float = 1.0, hi_pct: float = 99.5) -> tuple[float, float]:
    """Percentile window for MR (arbitrary units -> no fixed presets possible)."""
    sample = volume[::2, ::4, ::4]
    lo, hi = np.percentile(sample, [lo_pct, hi_pct])
    return float((lo + hi) / 2), float(max(hi - lo, 1.0))


def apply_window(img: np.ndarray, level: float, width: float) -> np.ndarray:
    lo = level - width / 2.0
    out = (img.astype(np.float32) - lo) / max(width, 1e-6)
    return (np.clip(out, 0.0, 1.0) * 255.0).astype(np.uint8)


def overlay(
    gray_u8: np.ndarray,
    masks: list[tuple[np.ndarray, tuple[int, int, int]]],
    alpha: float = 0.45,
    seed: tuple[int, int] | None = None,
    contour_only: bool = False,
) -> np.ndarray:
    """RGB image with semi-transparent coloured masks (and an optional seed marker)."""
    from scipy import ndimage as ndi

    rgb = np.repeat(gray_u8[..., None], 3, axis=2).astype(np.float32)
    for mask, color in masks:
        if mask is None or not mask.any():
            continue
        m = mask ^ ndi.binary_erosion(mask) if contour_only else mask
        col = np.array(color, dtype=np.float32)
        a = 1.0 if contour_only else alpha
        rgb[m] = (1 - a) * rgb[m] + a * col
    if seed is not None:
        y, x = seed
        r = max(2, gray_u8.shape[0] // 128)
        rgb[max(y - r, 0) : y + r + 1, max(x - r, 0) : x + r + 1] = (255, 255, 0)
    return rgb.astype(np.uint8)


def to_pil(rgb_or_gray: np.ndarray, aspect: float = 1.0, max_side: int | None = None) -> Image.Image:
    """PIL image, stretched vertically by ``aspect`` (= dy/dx or dz/dx) for true proportions."""
    im = Image.fromarray(rgb_or_gray)
    w, h = im.size
    new_h = max(1, int(round(h * aspect)))
    if new_h != h:
        im = im.resize((w, new_h), Image.BILINEAR)
    if max_side and max(im.size) > max_side:
        s = max_side / max(im.size)
        im = im.resize((max(1, int(im.size[0] * s)), max(1, int(im.size[1] * s))), Image.BILINEAR)
    return im
