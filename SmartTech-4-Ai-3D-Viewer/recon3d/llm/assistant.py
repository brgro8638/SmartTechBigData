"""Prompt construction, image rendering and validated LLM calls."""
from __future__ import annotations

import io
import json
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw
from pydantic import BaseModel, ValidationError
from scipy import ndimage as ndi

from ..config import SETTINGS
from ..windowing import apply_window, overlay
from .backends import LLMBackend, LLMReply
from .schemas import ReconstructionPlan, SegmentationAssessment, strict_json_schema

SYSTEM_REVIEW = (
    "You are a careful assistant for medical image segmentation quality control in a teaching project. "
    "You review a binary segmentation drawn on MR or CT images. You are not making a diagnosis. "
    "Base every statement on the images and the numbers provided; if unsure, say so and lower your confidence. "
    "Answer only with JSON that matches the provided schema."
)

SYSTEM_PLAN = (
    "You plan an automatic 3D surface reconstruction from a DICOM volume for a teaching project. "
    "From the downsampled images and intensity statistics, choose the most prominent coherent structure "
    "and an intensity interval that isolates it from background. Answer only with JSON matching the schema."
)


def _png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _tile(rgb: np.ndarray, label: str, size: int, aspect: float) -> Image.Image:
    im = Image.fromarray(rgb)
    w, h = im.size
    im = im.resize((w, max(1, int(round(h * aspect)))), Image.BILINEAR)
    s = size / max(im.size)
    im = im.resize((max(1, int(im.size[0] * s)), max(1, int(im.size[1] * s))), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), (0, 0, 0))
    canvas.paste(im, ((size - im.size[0]) // 2, (size - im.size[1]) // 2))
    d = ImageDraw.Draw(canvas)
    d.rectangle([0, 0, 8 * len(label) + 8, 16], fill=(0, 0, 0))
    d.text((4, 2), label, fill=(255, 255, 0))
    return canvas


def key_slices(mask: np.ndarray, n: int = 4) -> list[int]:
    """Evenly spaced slices across the mask's extent (always includes the largest one)."""
    areas = mask.reshape(mask.shape[0], -1).sum(axis=1)
    idx = np.nonzero(areas)[0]
    if idx.size == 0:
        return [mask.shape[0] // 2]
    picks = set(np.linspace(idx[0], idx[-1], n).round().astype(int).tolist())
    picks.add(int(np.argmax(areas)))
    return sorted(picks)[: n + 1]


def render_review_images(
    data: np.ndarray, mask: np.ndarray, spacing: tuple[float, float, float], level: float, width: float, tile: int | None = None
) -> tuple[list[bytes], list[int]]:
    """Image 1: key-slice montage with red contour. Image 2: MIP with mask outline."""
    tile = tile or SETTINGS.llm_image_size
    dz, dy, dx = spacing
    ks = key_slices(mask)
    tiles = [
        _tile(overlay(apply_window(data[k], level, width), [(mask[k], (255, 40, 40))], contour_only=True), f"slice {k}", tile, dy / dx)
        for k in ks
    ]
    cols = min(3, len(tiles))
    rows = int(np.ceil(len(tiles) / cols))
    montage = Image.new("RGB", (cols * tile, rows * tile))
    for i, t in enumerate(tiles):
        montage.paste(t, ((i % cols) * tile, (i // cols) * tile))
    # Projection along the slice axis shows the whole 3D extent of the mask at once.
    mip = apply_window(data.max(axis=0), level, width)
    mip_img = _tile(overlay(mip, [(mask.any(axis=0), (255, 40, 40))], contour_only=True), "projection (all slices)", tile * 2 // 1 if rows == 1 else tile * 2, dy / dx)
    return [_png(montage), _png(mip_img)], ks


# Reference volumes given to the LLM, because small models misremember anatomical sizes.
REFERENCE_VOLUMES_ML = {
    "lateral ventricles (both, adult)": (7, 30),
    "whole ventricular system (adult)": (15, 40),
    "one eye globe": (6, 8),
    "urinary bladder (normal filling)": (150, 500),
    "one kidney": (120, 200),
    "liver": (1200, 1800),
    "spleen": (100, 250),
    "common + internal carotid artery lumen, one side, neck segment": (2, 8),
    "both vertebral arteries + basilar artery lumen (neck to skull base)": (2, 5),
    "intracranial volume (adult)": (1200, 1700),
    "phantom sphere r=20 mm": (33.5, 33.5),
}


REFERENCE_KEYWORDS = {
    "ventric": "lateral ventricles (both, adult)",
    "globe": "one eye globe",
    "eye": "one eye globe",
    "bladder": "urinary bladder (normal filling)",
    "kidney": "one kidney",
    "liver": "liver",
    "spleen": "spleen",
    "carotid": "common + internal carotid artery lumen, one side, neck segment",
    "vertebr": "both vertebral arteries + basilar artery lumen (neck to skull base)",
    "basilar": "both vertebral arteries + basilar artery lumen (neck to skull base)",
    "intracranial": "intracranial volume (adult)",
    "sphere": "phantom sphere r=20 mm",
}


def reference_for(structure_name: str) -> tuple[str, tuple[float, float]] | None:
    """Look up the reference range for a structure name (simple keyword retrieval)."""
    name = structure_name.lower()
    for kw, ref in REFERENCE_KEYWORDS.items():
        if kw in name:
            return ref, REFERENCE_VOLUMES_ML[ref]
    return None


def automatic_checks(data: np.ndarray, mask: np.ndarray, spacing: tuple[float, float, float]) -> list[str]:
    """Deterministic red flags computed by code - evidence the LLM can reason over."""
    flags: list[str] = []
    areas = mask.reshape(mask.shape[0], -1).sum(axis=1).astype(float)
    nz = np.nonzero(areas)[0]
    for a, b in zip(nz[:-1], nz[1:]):
        if b == a + 1 and min(areas[a], areas[b]) > 0 and max(areas[a], areas[b]) / min(areas[a], areas[b]) > 3:
            flags.append(f"area jumps more than 3x between slices {a} and {b} (typical sign of a leak)")
    zz, yy, xx = np.nonzero(mask)
    ext = [(np.ptp(zz) + 1) * spacing[0], (np.ptp(yy) + 1) * spacing[1], (np.ptp(xx) + 1) * spacing[2]]
    flags.append(f"mask extent (slice, row, col) = {ext[0]:.0f} x {ext[1]:.0f} x {ext[2]:.0f} mm")
    fov = [mask.shape[0] * spacing[0], mask.shape[1] * spacing[1], mask.shape[2] * spacing[2]]
    if any(e > 0.6 * f for e, f in zip(ext[1:], fov[1:])):
        flags.append("mask spans more than 60 % of the field of view in-plane (suspicious for a leak)")
    edge = mask[:, 0, :].any() or mask[:, -1, :].any() or mask[:, :, 0].any() or mask[:, :, -1].any()
    if edge:
        flags.append("mask touches the image border")
    if mask.any():
        shell = ndi.binary_dilation(mask, iterations=2) & ~mask
        inside_q1 = np.percentile(data[mask], 25)
        if shell.any() and np.percentile(data[shell], 50) > inside_q1:
            flags.append("intensities just outside the mask overlap the inside (weak boundary)")
    return flags


def intensity_stats(data: np.ndarray, mask: np.ndarray, shell_vox: int = 2) -> dict[str, list[float]]:
    """Percentiles (5/25/50/75/95) inside the mask and in a thin shell just outside it."""
    shell = ndi.binary_dilation(mask, iterations=shell_vox) & ~mask
    q = [5, 25, 50, 75, 95]
    out = {"inside_mask_percentiles_5_25_50_75_95": np.percentile(data[mask], q).round(1).tolist() if mask.any() else []}
    out["shell_outside_mask_percentiles_5_25_50_75_95"] = np.percentile(data[shell], q).round(1).tolist() if shell.any() else []
    sample = data[::2, ::4, ::4]
    out["whole_volume_percentiles_5_25_50_75_95_99"] = np.percentile(sample, q + [99]).round(1).tolist()
    return out


@dataclass
class LLMResult:
    parsed: BaseModel | None
    replies: list[LLMReply] = field(default_factory=list)
    error: str | None = None
    prompt_text: str = ""
    retried: bool = False
    # shape-valid answer that still failed the context check after the retry (shown with a warning)
    unchecked: BaseModel | None = None


def call_validated(
    backend: LLMBackend,
    system: str,
    text: str,
    images: list[bytes],
    model: type[BaseModel],
    extra_check: Callable[[BaseModel], str | None] | None = None,
) -> LLMResult:
    """Ask once; if the JSON is invalid (shape, values or ``extra_check``), retry ONCE with the error."""
    schema = strict_json_schema(model)
    replies: list[LLMReply] = []
    prompt = text
    last_shape_valid: BaseModel | None = None
    for attempt in range(2):
        try:
            reply = backend.complete_json(system, prompt, images, schema)
        except Exception as exc:
            return LLMResult(None, replies, f"{type(exc).__name__}: {exc}", text, attempt > 0)
        replies.append(reply)
        try:
            parsed = model.model_validate_json(reply.text)
            last_shape_valid = parsed
            problem = extra_check(parsed) if extra_check else None
            if problem is None:
                return LLMResult(parsed, replies, None, text, attempt > 0)
            err: object = problem
        except ValidationError as exc:
            err = exc.errors(include_url=False)
        prompt = (
            f"{text}\n\nYour previous answer was invalid:\n{reply.text[:1500]}\n\n"
            f"Validation errors: {json.dumps(err, default=str)[:1500]}\nReturn corrected JSON only."
        )
    return LLMResult(None, replies, "Answer still invalid after one retry.", text, True, unchecked=last_shape_valid)


@dataclass
class Audit:
    """Result of checking the LLM's answer against measurements (guardrails)."""

    flags: list[str]
    effective_plausibility: str
    safe_range: tuple[float, float] | None
    range_source: str


def audit_assessment(
    a: SegmentationAssessment,
    measured_ml: float,
    seed_value: float,
    auto_flags: list[str],
    fallback_range: tuple[float, float],
) -> Audit:
    """Guardrails: never trust generated numbers blindly - re-check them in code."""
    flags: list[str] = []
    eff = a.volume_plausibility
    lo, hi = a.typical_volume_ml_low, a.typical_volume_ml_high
    if measured_ml > 1.25 * hi:
        computed = "too_large"
    elif measured_ml < 0.8 * lo:
        computed = "too_small"
    else:
        computed = "plausible"
    if computed != a.volume_plausibility and a.volume_plausibility != "uncertain":
        flags.append(f"LLM says '{a.volume_plausibility}', but {measured_ml:.1f} ml vs its own range {lo:g}-{hi:g} ml is '{computed}'.")
        eff = computed
    ref = reference_for(a.structure_identified)
    if ref is not None:
        rname, (rlo, rhi) = ref
        if hi < 0.5 * rlo or lo > 2 * rhi:
            flags.append(f"LLM range {lo:g}-{hi:g} ml disagrees with reference '{rname}' {rlo}-{rhi} ml (hallucinated prior).")
        ref_verdict = "too_large" if measured_ml > 1.25 * rhi else "too_small" if measured_ml < 0.8 * rlo else "plausible"
        if ref_verdict != eff:
            flags.append(f"Against the reference table the measured {measured_ml:.1f} ml is '{ref_verdict}'.")
            eff = ref_verdict
    if a.quality == "good" and any("leak" in f for f in auto_flags):
        flags.append("LLM rates quality 'good' although the automatic checks report a likely leak.")
    if a.suggested_lower <= seed_value <= a.suggested_upper:
        rng, src = (a.suggested_lower, a.suggested_upper), "LLM"
    else:
        flags.append(f"Suggested interval [{a.suggested_lower:.0f}, {a.suggested_upper:.0f}] excludes the seed value {seed_value:.0f}; "
                     "offering the classical seed-statistics interval instead.")
        rng, src = fallback_range, "classical seed statistics (LLM suggestion rejected)"
    return Audit(flags, eff, rng, src)


def review_segmentation(
    backend: LLMBackend,
    data: np.ndarray,
    mask: np.ndarray,
    spacing: tuple[float, float, float],
    units: str,
    modality: str,
    body_part: str,
    level: float,
    width: float,
    current_range: tuple[float, float],
    volumes_ml: dict[str, float],
    intended_structure: str,
    seed_value: float | None = None,
) -> tuple[LLMResult, list[bytes]]:
    images, ks = render_review_images(data, mask, spacing, level, width)
    if seed_value is None:
        seed_value = float(np.median(data[mask]))
    areas = (mask.reshape(mask.shape[0], -1).sum(axis=1) * spacing[1] * spacing[2] / 100).round(2)
    nz = np.nonzero(areas)[0]
    profile = {int(k): float(areas[k]) for k in nz}
    text = f"""Segmentation review request.
Modality: {modality}; body region: {body_part or 'unknown'}; intensity units: {units}
(for MR the units are arbitrary scanner values, not Hounsfield units).
Volume grid (slices, rows, cols): {mask.shape}; voxel spacing (slice, row, col) in mm: {tuple(round(s, 3) for s in spacing)}.
The user intends to segment: {intended_structure or 'not specified'}.
Method: seeded 3D region growing with intensity interval [{current_range[0]:.0f}, {current_range[1]:.0f}].
Measured volume: voxel counting {volumes_ml['voxel']:.2f} ml, marching-cubes mesh {volumes_ml['mesh']:.2f} ml.
Seed (user click) value: {seed_value:.0f} - any suggested interval MUST contain it.
Intensity statistics: {json.dumps(intensity_stats(data, mask))}
Automatic checks computed by code: {json.dumps(automatic_checks(data, mask, spacing))}
Reference adult volumes in ml (use these, do not guess): {json.dumps(REFERENCE_VOLUMES_ML)}
Segmented area per slice in cm^2 (slice: area): {json.dumps(profile)}
Image 1 shows slices {ks} with the mask contour in red (slice number in yellow).
Image 2 shows a maximum-intensity projection through all slices with the outline of the mask's projection in red.

Tasks: first write observations (images + automatic checks + compare the measured volume with the reference table);
then identify the structure; judge quality; list leaks (mask spreading into neighbouring structures, often a sudden
jump in the area profile) and under-segmentation with slice numbers; suggest an intensity interval that would
include the structure and exclude neighbours (use the statistics); state a typical volume range for this structure
in adults and whether the measured volume is plausible; write a short volume report."""

    def must_contain_seed(a: BaseModel) -> str | None:
        assert isinstance(a, SegmentationAssessment)
        if not (a.suggested_lower <= seed_value <= a.suggested_upper):
            return (f"suggested interval [{a.suggested_lower}, {a.suggested_upper}] does not contain the seed value "
                    f"{seed_value:.0f}; region growing would return nothing.")
        return None

    return call_validated(backend, SYSTEM_REVIEW, text, images, SegmentationAssessment, must_contain_seed), images


def threshold_candidates(data: np.ndarray, spacing: tuple[float, float, float]) -> list[dict]:
    """Measured options for the planner: fraction of voxels and largest component per threshold."""
    vox_ml = spacing[0] * spacing[1] * spacing[2] / 1000.0
    out = []
    for p in (90, 95, 97.5, 99, 99.5, 99.9):
        t = float(np.percentile(data[::2, ::2, ::2], p))
        m = data >= t
        lab, n = ndi.label(m)
        largest = int(np.bincount(lab.ravel())[1:].max()) if n else 0
        out.append({"lower": round(t, 1), "fraction_of_voxels": round(float(m.mean()), 4), "components": int(n),
                    "largest_component_ml": round(largest * vox_ml, 2)})
    return out


def audit_plan(plan: ReconstructionPlan, data: np.ndarray, max_fraction: float = 0.15) -> list[str]:
    """Guardrail for part b: reject plans that select (mostly) background or nothing."""
    frac = float(((data >= plan.threshold_lower) & (data <= plan.threshold_upper)).mean())
    flags = []
    if frac > max_fraction:
        flags.append(f"plan selects {100 * frac:.0f} % of all voxels - that is background, not a structure")
    if frac == 0:
        flags.append("plan selects no voxels")
    return flags


def plan_reconstruction(
    backend: LLMBackend, data: np.ndarray, spacing: tuple[float, float, float], units: str, modality: str, body_part: str, level: float, width: float, n_slices: int
) -> tuple[LLMResult, list[bytes]]:
    """Part b (many slices): the LLM chooses target + threshold, our code builds the mesh."""
    tile = SETTINGS.llm_image_size
    dz, dy, dx = spacing
    ks = np.linspace(0, data.shape[0] - 1, 6).round().astype(int).tolist()
    empty = np.zeros(data.shape[1:], bool)
    tiles = [_tile(overlay(apply_window(data[k], level, width), [(empty, (0, 0, 0))]), f"slice {k}", tile, dy / dx) for k in ks]
    montage = Image.new("RGB", (3 * tile, 2 * tile))
    for i, t in enumerate(tiles):
        montage.paste(t, ((i % 3) * tile, (i // 3) * tile))
    mip = _tile(overlay(apply_window(data.max(axis=0), level, width), []), "max projection", tile * 2, dy / dx)
    images = [_png(montage), _png(mip)]
    sample = data[::2, ::4, ::4]
    pct = dict(zip([1, 5, 25, 50, 75, 95, 99, 99.9], np.percentile(sample, [1, 5, 25, 50, 75, 95, 99, 99.9]).round(1).tolist()))
    hist, edges = np.histogram(sample, bins=24)
    candidates = threshold_candidates(data, spacing)
    text = f"""Automatic 3D reconstruction request ({n_slices} slices).
Modality: {modality}; body region: {body_part or 'unknown'}; units: {units} (MR = arbitrary units).
Grid (slices, rows, cols): {data.shape}; spacing (slice, row, col) mm: {tuple(round(s, 3) for s in spacing)}.
Intensity percentiles: {json.dumps(pct)}
Histogram (24 bins) counts: {hist.tolist()}; bin edges: {edges.round(0).tolist()}
Measured candidate lower thresholds (upper = max), computed by code - prefer one of these:
{json.dumps(candidates)}
Background usually occupies most voxels (around the median); a structure worth reconstructing is
usually a small fraction (< 5 %) of the volume.
Image 1: six slices spread through the volume. Image 2: maximum-intensity projection.
Choose ONE target structure that is bright/dark enough to isolate by thresholding (e.g. contrast-filled vessels,
bone, CSF), an intensity interval, whether to keep only the largest connected component, a minimum component
volume in ml, and smoothing (0-2 voxels). Explain briefly."""
    return call_validated(backend, SYSTEM_PLAN, text, images, ReconstructionPlan), images
