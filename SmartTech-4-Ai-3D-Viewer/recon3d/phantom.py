"""Synthetic CT phantom with analytically known volumes, written as a real DICOM series."""
from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid


@dataclass(frozen=True)
class PhantomSpec:
    shape: tuple[int, int, int] = (48, 160, 160)  # (z, y, x)
    spacing: tuple[float, float, float] = (2.5, 0.8, 0.8)  # (dz, dy, dx) mm, anisotropic
    background_hu: int = 0  # water
    noise_sd: float = 12.0
    sphere_center_mm: tuple[float, float, float] = (60.0, 64.0, 40.0)  # (z, y, x)
    sphere_radius_mm: float = 20.0
    sphere_hu: int = 400  # bone-like
    ellipsoid_center_mm: tuple[float, float, float] = (60.0, 64.0, 92.0)
    ellipsoid_semi_axes_mm: tuple[float, float, float] = (24.0, 30.0, 18.0)  # (c_z, b_y, a_x)
    ellipsoid_hu: int = 80  # soft-tissue-like
    supersample: int = 3
    seed: int = 7

    @property
    def sphere_volume_ml(self) -> float:
        return 4.0 / 3.0 * np.pi * self.sphere_radius_mm**3 / 1000.0

    @property
    def ellipsoid_volume_ml(self) -> float:
        c, b, a = self.ellipsoid_semi_axes_mm
        return 4.0 / 3.0 * np.pi * a * b * c / 1000.0


def _coverage(spec: PhantomSpec, inside) -> np.ndarray:
    """Fraction of every voxel inside a shape, estimated with s^3 sub-samples per voxel."""
    nz, ny, nx = spec.shape
    dz, dy, dx = spec.spacing
    s = spec.supersample
    offs = (np.arange(s) + 0.5) / s - 0.5  # sub-sample offsets in voxel units
    frac = np.zeros(spec.shape, dtype=np.float32)
    zc = (np.arange(nz) + 0.5) * dz
    yc = (np.arange(ny) + 0.5) * dy
    xc = (np.arange(nx) + 0.5) * dx
    for oz in offs:
        Z = (zc + oz * dz)[:, None, None]
        for oy in offs:
            Y = (yc + oy * dy)[None, :, None]
            for ox in offs:
                X = (xc + ox * dx)[None, None, :]
                frac += inside(Z, Y, X)
    return frac / s**3


def make_phantom_array(spec: PhantomSpec = PhantomSpec()) -> np.ndarray:
    """Return the phantom in HU as int16 (z, y, x)."""
    cz, cy, cx = spec.sphere_center_mm
    r = spec.sphere_radius_mm
    ez, ey, ex = spec.ellipsoid_center_mm
    c, b, a = spec.ellipsoid_semi_axes_mm
    sphere = _coverage(spec, lambda Z, Y, X: ((Z - cz) ** 2 + (Y - cy) ** 2 + (X - cx) ** 2) <= r * r)
    ellip = _coverage(
        spec, lambda Z, Y, X: ((Z - ez) / c) ** 2 + ((Y - ey) / b) ** 2 + ((X - ex) / a) ** 2 <= 1.0
    )
    hu = (
        spec.background_hu
        + sphere * (spec.sphere_hu - spec.background_hu)
        + ellip * (spec.ellipsoid_hu - spec.background_hu)
    )
    rng = np.random.default_rng(spec.seed)
    hu += rng.normal(0.0, spec.noise_sd, size=hu.shape).astype(np.float32)
    return np.rint(hu).astype(np.int16)


def write_phantom_series(
    out_dir: Path,
    spec: PhantomSpec = PhantomSpec(),
    shuffle_filenames: bool = True,
    slice_thickness_tag: float | None = None,
) -> Path:
    """Write the phantom as a CT DICOM series."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.dcm"):
        old.unlink()
    hu = make_phantom_array(spec)
    nz = hu.shape[0]
    dz, dy, dx = spec.spacing
    study_uid, series_uid, frame_uid = generate_uid(), generate_uid(), generate_uid()
    rng = np.random.default_rng(spec.seed + 1)
    names = rng.permutation(nz) if shuffle_filenames else np.arange(nz)
    today = _dt.date.today().strftime("%Y%m%d")

    for k in range(nz):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = CTImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = FileDataset(str(out_dir / f"{names[k]:04d}.dcm"), {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID = CTImageStorage
        ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
        ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = study_uid, series_uid, frame_uid
        ds.PatientName = "PHANTOM^SYNTHETIC"
        ds.PatientID = "PHANTOM"
        ds.StudyDate = ds.SeriesDate = today
        ds.Modality = "CT"
        ds.BodyPartExamined = "PHANTOM"
        ds.SeriesDescription = "Sphere + ellipsoid phantom"
        ds.Manufacturer = "recon3d synthetic"
        ds.KVP = 120
        # InstanceNumber is deliberately scrambled too - it must not be trusted either.
        ds.InstanceNumber = int(names[k]) + 1
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]  # axial
        ds.ImagePositionPatient = [0.0, 0.0, float(k * dz)]
        ds.PixelSpacing = [dy, dx]
        ds.SliceThickness = float(slice_thickness_tag if slice_thickness_tag is not None else dz)
        ds.Rows, ds.Columns = hu.shape[1], hu.shape[2]
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, 12, 11
        ds.PixelRepresentation = 0  # unsigned
        ds.RescaleIntercept, ds.RescaleSlope = -1024, 1
        ds.WindowCenter, ds.WindowWidth = 40, 400
        stored = np.clip(hu[k].astype(np.int32) + 1024, 0, 4095).astype(np.uint16)
        ds.PixelData = stored.tobytes()
        ds.save_as(ds.filename, enforce_file_format=True)
    return out_dir


def default_phantom_dir() -> Path:
    from .config import DATA_DIR

    return DATA_DIR / "phantom"


def ensure_phantom() -> Path:
    """Create the default phantom on first use (it is git-ignored and cheap to rebuild)."""
    d = default_phantom_dir()
    if len(list(d.glob("*.dcm"))) != PhantomSpec().shape[0]:
        write_phantom_series(d)
    return d


if __name__ == "__main__":  # python -m recon3d.phantom
    path = ensure_phantom()
    spec = PhantomSpec()
    print(f"Phantom written to {path}")
    print(f"Sphere: {spec.sphere_volume_ml:.2f} ml, ellipsoid: {spec.ellipsoid_volume_ml:.2f} ml")
