"""SAM2 (Segment Anything 2, hiera-tiny) as a promptable 2D+3D segmenter."""
from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np
import torch

from .config import SETTINGS
from .resources import peak_rss_mb, pick_device, release

IMG_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMG_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


# SAM2's own loader keeps every frame as a 3x1024x1024 float32 tensor (~870 MB for 69 slices);
# SAM2 only reads images[i] and len(images), so frames are built one at a time instead.
class LazyFrames:
    """Sequence of SAM2-ready frames computed on access from a (n, h, w) uint8 stack."""

    def __init__(self, frames_u8: np.ndarray, image_size: int):
        self.frames = frames_u8
        self.size = image_size

    def __len__(self) -> int:
        return self.frames.shape[0]

    def __getitem__(self, i: int) -> torch.Tensor:
        t = torch.from_numpy(self.frames[i].astype(np.float32) / 255.0)[None, None]
        # SAM2's own loader squashes frames to a square image_size x image_size; we match it.
        t = torch.nn.functional.interpolate(t, size=(self.size, self.size), mode="bilinear", align_corners=False)[0]
        t = t.expand(3, -1, -1)  # greyscale -> 3 channels
        # contiguous(): Metal on macOS 14 crashes on strided views moved to the GPU
        return ((t - IMG_MEAN) / IMG_STD).contiguous()


@contextmanager
def _patched_loader(frames_u8: np.ndarray):
    """Temporarily replace SAM2's frame loader with our lazy, low-memory one."""
    import sam2.sam2_video_predictor as vp

    original = vp.load_video_frames

    def _load(video_path, image_size, offload_video_to_cpu, **kwargs):  # noqa: ARG001
        return LazyFrames(frames_u8, image_size), frames_u8.shape[1], frames_u8.shape[2]

    vp.load_video_frames = _load
    try:
        yield
    finally:
        vp.load_video_frames = original


@dataclass
class Sam2Result:
    mask: np.ndarray  # bool (z, y, x)
    seed_slice_mask: np.ndarray  # bool (y, x) - the pure 2D result on the prompted slice
    seconds: float
    device: str
    peak_rss_mb: float
    z_range: tuple[int, int]
    notes: list[str] = field(default_factory=list)


def sam2_available() -> tuple[bool, str]:
    try:
        import sam2  # noqa: F401
    except ImportError:
        return False, "Python package 'sam2' not installed (run scripts/setup.sh)."
    if not SETTINGS.sam2_checkpoint.exists():
        return False, f"Checkpoint missing: {SETTINGS.sam2_checkpoint} (run scripts/download_models.py)."
    return True, "ok"


def sam2_propagate(
    volume_u8: np.ndarray,
    seed: tuple[int, int, int],
    z_range: tuple[int, int] | None = None,
    box: tuple[int, int, int, int] | None = None,
    negative_points: list[tuple[int, int]] | None = None,
) -> Sam2Result:
    """Segment from one click and propagate through the slices in both directions."""
    from sam2.build_sam import build_sam2_video_predictor

    t0 = time.perf_counter()
    nz = volume_u8.shape[0]
    z0, z1 = z_range if z_range is not None else (0, nz - 1)
    z0, z1 = max(0, z0), min(nz - 1, z1)
    sz, sy, sx = seed
    if not (z0 <= sz <= z1):
        raise ValueError("Seed slice must lie inside the propagation range.")
    frames = np.ascontiguousarray(volume_u8[z0 : z1 + 1])
    device = pick_device(mps_needs_macos=15)  # see resources.pick_device: Metal crash on macOS 14
    notes: list[str] = []

    predictor = build_sam2_video_predictor(SETTINGS.sam2_config, str(SETTINGS.sam2_checkpoint), device=device)
    mask = np.zeros(volume_u8.shape, dtype=bool)
    seed_mask = np.zeros(volume_u8.shape[1:], dtype=bool)
    try:
        with torch.inference_mode(), _patched_loader(frames):
            state = predictor.init_state(video_path="<in-memory>", offload_video_to_cpu=True, offload_state_to_cpu=True)
            pts = [[sx, sy]] + [[x, y] for (y, x) in (negative_points or [])]
            lbl = [1] + [0] * len(negative_points or [])
            _, _, logits = predictor.add_new_points_or_box(
                state,
                frame_idx=sz - z0,
                obj_id=1,
                points=np.array(pts, dtype=np.float32),
                labels=np.array(lbl, dtype=np.int32),
                box=None if box is None else np.array(box, dtype=np.float32),
            )
            seed_mask = (logits[0, 0] > 0).cpu().numpy()
            # forward (towards higher slice index), then backward from the same seed slice
            for reverse in (False, True):
                for f_idx, _, out_logits in predictor.propagate_in_video(state, start_frame_idx=sz - z0, reverse=reverse):
                    mask[z0 + f_idx] = (out_logits[0, 0] > 0).cpu().numpy()
            predictor.reset_state(state)
            del state
    finally:
        del predictor
        release()
    if not mask[sz].any():
        notes.append("SAM2 returned an empty mask on the seed slice - try a box prompt or another click.")
    return Sam2Result(
        mask=mask,
        seed_slice_mask=seed_mask,
        seconds=time.perf_counter() - t0,
        device=device,
        peak_rss_mb=peak_rss_mb(),
        z_range=(z0, z1),
        notes=notes,
    )


def box_from_mask(mask2d: np.ndarray, margin: int = 3) -> tuple[int, int, int, int] | None:
    """Bounding box (x0, y0, x1, y1) of a 2D mask - lets the classical result prompt SAM2."""
    ys, xs = np.nonzero(mask2d)
    if ys.size == 0:
        return None
    h, w = mask2d.shape
    return (max(int(xs.min()) - margin, 0), max(int(ys.min()) - margin, 0), min(int(xs.max()) + margin, w - 1), min(int(ys.max()) + margin, h - 1))
