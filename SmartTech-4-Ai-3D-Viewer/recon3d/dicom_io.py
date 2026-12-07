"""DICOM series discovery, loading, geometric sorting and intensity calibration."""
from __future__ import annotations

import re
import warnings
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pydicom

# Tags that are safe to show/send: acquisition geometry and technique only.
# Deliberately NOT included: names, IDs, birth date, dates/times, institution, UIDs.
SAFE_TAGS: tuple[str, ...] = (
    "Modality",
    "BodyPartExamined",
    "SeriesDescription",
    "Manufacturer",
    "MagneticFieldStrength",
    "KVP",
    "RepetitionTime",
    "EchoTime",
    "Rows",
    "Columns",
    "PixelSpacing",
    "SliceThickness",
    "SpacingBetweenSlices",
    "ImageOrientationPatient",
    "RescaleSlope",
    "RescaleIntercept",
    "BitsStored",
    "PhotometricInterpretation",
)

INT16_MIN, INT16_MAX = np.iinfo(np.int16).min, np.iinfo(np.int16).max


@dataclass
class SeriesInfo:
    """A lightweight description of one series found on disk (no pixel data loaded)."""

    uid: str
    label: str
    modality: str
    n_files: int
    files: list[Path]


@dataclass
class Volume:
    """A calibrated 3D image in (z, y, x) order with physical spacing in millimetres."""

    data: np.ndarray
    spacing: tuple[float, float, float]  # (dz, dy, dx) in mm
    modality: str
    units: str  # "HU" for CT, "a.u." (arbitrary units) otherwise
    metadata: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    slice_positions: np.ndarray | None = None  # projection on the slice normal (mm)
    label: str = ""
    # 3x3 matrix whose columns are the patient-space directions of the array axes
    # (x = column index, y = row index, z = slice index). Used to show meshes head-up.
    direction: np.ndarray | None = None

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(self.data.shape)  # type: ignore[return-value]

    @property
    def voxel_volume_mm3(self) -> float:
        dz, dy, dx = self.spacing
        return float(dz * dy * dx)

    @property
    def is_ct(self) -> bool:
        return self.modality.upper() == "CT"


def _clean_label(folder: Path, description: str) -> str:
    """Human-readable series label without leading study dates (dates are identifying)."""
    parent = re.sub(r"^\d{6,8}[_\- ]*", "", folder.parent.name)
    name = re.sub(r"^\d{6,8}[_\- ]*", "", folder.name)
    desc = description or name
    return f"{parent} / {desc}" if parent else desc


def list_series(root: Path) -> list[SeriesInfo]:
    """Find all DICOM series under ``root`` (grouped by SeriesInstanceUID)."""
    groups: dict[str, list[Path]] = defaultdict(list)
    meta: dict[str, tuple[str, str, Path]] = {}
    for path in sorted(Path(root).rglob("*")):
        if not path.is_file() or path.name.startswith("."):
            continue
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True)
        except Exception:  # not a DICOM file -> skip silently
            continue
        if "ImagePositionPatient" not in ds and "PixelSpacing" not in ds:
            continue  # e.g. DICOMDIR or structured reports
        uid = str(getattr(ds, "SeriesInstanceUID", path.parent))
        groups[uid].append(path)
        if uid not in meta:
            meta[uid] = (str(getattr(ds, "Modality", "OT")), str(getattr(ds, "SeriesDescription", "")), path.parent)
    out = []
    for uid, files in groups.items():
        modality, desc, folder = meta[uid]
        out.append(SeriesInfo(uid, _clean_label(folder, desc), modality, len(files), files))
    return sorted(out, key=lambda s: s.label)


def slice_normal(orientation: list[float]) -> np.ndarray:
    """Normal of the slice plane: cross product of the row and column direction cosines."""
    o = np.asarray(orientation, dtype=float)
    n = np.cross(o[:3], o[3:])
    return n / np.linalg.norm(n)


def sort_slices(datasets: list[pydicom.Dataset]) -> tuple[list[pydicom.Dataset], np.ndarray]:
    """Sort slices by their position along the slice normal (NOT by filename)."""
    normal = slice_normal(datasets[0].ImageOrientationPatient)
    positions = np.array([float(np.dot(normal, np.asarray(ds.ImagePositionPatient, float))) for ds in datasets])
    order = np.argsort(positions, kind="stable")
    return [datasets[i] for i in order], positions[order]


def compute_slice_spacing(positions: np.ndarray, slice_thickness: float | None) -> tuple[float, list[str]]:
    """Derive the true slice spacing from sorted positions and collect warnings."""
    msgs: list[str] = []
    if len(positions) < 2:
        return float(slice_thickness or 1.0), ["Single slice: slice spacing taken from SliceThickness."]
    gaps = np.diff(positions)
    if np.any(gaps < 1e-3):
        msgs.append(f"{int(np.sum(gaps < 1e-3))} duplicate slice position(s) found - removed.")
    gaps = gaps[gaps >= 1e-3]
    spacing = float(np.median(gaps))
    if gaps.size and (gaps.max() - gaps.min()) > 0.05 * spacing:
        msgs.append(
            f"Non-uniform slice gaps ({gaps.min():.2f}-{gaps.max():.2f} mm); using median {spacing:.2f} mm. "
            "Missing slices make voxel-count volumes slightly too small."
        )
    if slice_thickness and abs(float(slice_thickness) - spacing) > 0.05 * spacing:
        kind = "overlapping" if float(slice_thickness) > spacing else "gapped"
        msgs.append(
            f"SliceThickness tag ({float(slice_thickness):.2f} mm) differs from position-derived spacing "
            f"({spacing:.2f} mm): {kind} reconstruction. Spacing from positions is used for volumes."
        )
    return spacing, msgs


def safe_metadata(ds: pydicom.Dataset, n_slices: int) -> dict[str, str]:
    """Whitelist of non-identifying header fields for display / LLM context."""
    md = {"NumberOfSlices": str(n_slices)}
    for tag in SAFE_TAGS:
        if tag in ds:
            value = ds.data_element(tag).value
            if isinstance(value, (list, pydicom.multival.MultiValue)):
                value = ", ".join(f"{float(v):.4g}" for v in value)
            md[tag] = str(value)
    return md


def to_physical(ds: pydicom.Dataset) -> np.ndarray:
    """raw * slope + intercept -> int16 (HU for CT)."""
    raw = ds.pixel_array
    slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
    intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
    if slope == 1.0 and intercept == 0.0 and raw.dtype == np.int16:
        return raw
    phys = raw.astype(np.float32) * slope + intercept
    return np.clip(np.rint(phys), INT16_MIN, INT16_MAX).astype(np.int16)


def load_series(files: list[Path], label: str = "") -> Volume:
    """Load one series into a calibrated, geometrically sorted :class:`Volume`."""
    datasets = []
    for f in files:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ds = pydicom.dcmread(f)
        if "PixelData" in ds:
            datasets.append(ds)
    if not datasets:
        raise ValueError("No image slices found in this series.")

    msgs: list[str] = []
    shapes = {(int(d.Rows), int(d.Columns)) for d in datasets}
    if len(shapes) > 1:  # mixed matrix sizes (e.g. a localiser in the same series)
        main = max(shapes, key=lambda s: sum((int(d.Rows), int(d.Columns)) == s for d in datasets))
        datasets = [d for d in datasets if (int(d.Rows), int(d.Columns)) == main]
        msgs.append(f"Mixed image sizes; kept the {len(datasets)} slices of size {main}.")

    direction = None
    if all("ImagePositionPatient" in d and "ImageOrientationPatient" in d for d in datasets):
        o = np.asarray(datasets[0].ImageOrientationPatient, dtype=float)
        direction = np.column_stack([o[:3], o[3:], slice_normal(o)])
        datasets, positions = sort_slices(datasets)
        keep = np.concatenate([[True], np.diff(positions) >= 1e-3])  # drop exact duplicates
        datasets = [d for d, k in zip(datasets, keep) if k]
        positions = positions[keep]
    else:
        msgs.append("No ImagePositionPatient: falling back to InstanceNumber order.")
        datasets.sort(key=lambda d: int(getattr(d, "InstanceNumber", 0)))
        positions = np.arange(len(datasets), dtype=float) * float(getattr(datasets[0], "SliceThickness", 1.0) or 1.0)

    first = datasets[0]
    thickness = float(first.SliceThickness) if "SliceThickness" in first and first.SliceThickness else None
    dz, spacing_msgs = compute_slice_spacing(positions, thickness)
    msgs.extend(spacing_msgs)
    dy, dx = (float(v) for v in getattr(first, "PixelSpacing", [1.0, 1.0]))

    data = np.stack([to_physical(d) for d in datasets]).astype(np.int16, copy=False)
    modality = str(getattr(first, "Modality", "OT"))
    return Volume(
        data=data,
        spacing=(dz, dy, dx),
        modality=modality,
        units="HU" if modality.upper() == "CT" else "a.u.",
        metadata=safe_metadata(first, len(datasets)),
        warnings=msgs,
        slice_positions=positions,
        label=label,
        direction=direction,
    )


def load_folder(folder: Path) -> Volume:
    """Convenience: load the largest series found in ``folder``."""
    series = list_series(folder)
    if not series:
        raise ValueError(f"No DICOM series in {folder}")
    best = max(series, key=lambda s: s.n_files)
    return load_series(best.files, best.label)


def resample_inplane(vol: Volume, factor: int) -> Volume:
    """Downsample in-plane by an integer ``factor`` using block averaging."""
    if factor <= 1:
        return vol
    z, y, x = vol.data.shape
    y2, x2 = (y // factor) * factor, (x // factor) * factor
    out = np.empty((z, y2 // factor, x2 // factor), dtype=np.int16)
    for k in range(z):
        s = vol.data[k, :y2, :x2].astype(np.float32)
        out[k] = np.rint(s.reshape(y2 // factor, factor, x2 // factor, factor).mean(axis=(1, 3)))
    dz, dy, dx = vol.spacing
    return Volume(
        data=out,
        spacing=(dz, dy * factor, dx * factor),
        modality=vol.modality,
        units=vol.units,
        metadata=dict(vol.metadata),
        warnings=list(vol.warnings) + [f"Analysis grid downsampled in-plane x{factor}."],
        slice_positions=vol.slice_positions,
        label=vol.label,
        direction=vol.direction,
    )
