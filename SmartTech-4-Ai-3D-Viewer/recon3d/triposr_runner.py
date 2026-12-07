"""TripoSR single-image-to-3D, run in an isolated subprocess."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
from PIL import Image

from .config import OUTPUTS_DIR, PROJECT_ROOT, SETTINGS, THIRD_PARTY_DIR


# Image preparation (runs in the app process, cheap)
def prepare_rgba(gray_u8: np.ndarray, mask2d: np.ndarray, aspect: float = 1.0, size: int = 512, fill: float = 0.85) -> Image.Image:
    """Crop the object, make the background transparent, centre it on a square canvas."""
    ys, xs = np.nonzero(mask2d)
    if ys.size == 0:
        raise ValueError("Empty 2D mask - segment the object on the slice first.")
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop = gray_u8[y0:y1, x0:x1]
    alpha = (mask2d[y0:y1, x0:x1] * 255).astype(np.uint8)
    rgba = np.dstack([crop, crop, crop, alpha])
    im = Image.fromarray(rgba, "RGBA")
    w, h = im.size
    im = im.resize((w, max(1, int(round(h * aspect)))), Image.BILINEAR)
    s = fill * size / max(im.size)
    im = im.resize((max(1, int(im.size[0] * s)), max(1, int(im.size[1] * s))), Image.LANCZOS)
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    canvas.paste(im, ((size - im.size[0]) // 2, (size - im.size[1]) // 2), im)
    return canvas


def composite_on_grey(rgba: Image.Image) -> Image.Image:
    """TripoSR expects RGB with a neutral 50 % grey background (as in its run.py)."""
    a = np.asarray(rgba).astype(np.float32) / 255.0
    rgb = a[..., :3] * a[..., 3:4] + (1 - a[..., 3:4]) * 0.5
    return Image.fromarray((rgb * 255).astype(np.uint8), "RGB")


# Running in a subprocess (called from the app)
def triposr_available() -> tuple[bool, str]:
    if not (THIRD_PARTY_DIR / "TripoSR" / "tsr").exists():
        return False, "TripoSR source missing in third_party/ (run scripts/setup.sh)."
    if not (SETTINGS.triposr_dir / "model.ckpt").exists():
        return False, "TripoSR checkpoint missing in models/triposr (run scripts/download_models.py)."
    return True, "ok"


# A separate process returns all memory to the OS afterwards and isolates crashes from the app.
def run_triposr(image: Image.Image, tag: str = "triposr", device: str | None = None, timeout_s: int = 1800) -> dict:
    """Run TripoSR in a child process; try MPS first (if allowed), fall back to CPU."""
    work = OUTPUTS_DIR / "triposr"
    work.mkdir(parents=True, exist_ok=True)
    img_path = work / f"{tag}_input.png"
    out_path = work / f"{tag}.obj"
    image.save(img_path)
    from .resources import pick_device

    first = device or pick_device(mps_needs_macos=15)  # same Metal caveat as SAM2
    attempts = [first] + (["cpu"] if first != "cpu" else [])
    errors = []
    for dev in attempts:
        cmd = [
            sys.executable, "-m", "recon3d.triposr_runner",
            "--image", str(img_path), "--out", str(out_path), "--device", dev,
            "--resolution", str(SETTINGS.triposr_mc_resolution), "--chunk-size", str(SETTINGS.triposr_chunk_size),
        ]
        proc = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=timeout_s)
        lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("{")]
        if proc.returncode == 0 and lines:
            result = json.loads(lines[-1])
            result["device_used"] = dev
            result["fallbacks"] = errors
            return result
        errors.append(f"{dev}: exit {proc.returncode}: {proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else 'no output'}")
    raise RuntimeError("TripoSR failed: " + " | ".join(errors))


# Child process side
def _install_stubs() -> None:
    """Provide 'torchmcubes' and 'rembg' modules so TripoSR imports without them."""
    import torch
    from skimage import measure

    def marching_cubes(vol: "torch.Tensor", thresh: float):
        v = vol.detach().cpu().numpy()
        if not (v.min() < thresh < v.max()):
            return torch.zeros((0, 3)), torch.zeros((0, 3), dtype=torch.long)
        verts, faces, _, _ = measure.marching_cubes(v, level=thresh)
        # torchmcubes returns (x, y, z) = reversed array-index order; TripoSR re-reverses it.
        verts = np.ascontiguousarray(verts[:, ::-1])
        return torch.from_numpy(verts.copy()).float(), torch.from_numpy(faces.astype(np.int64))

    mc = types.ModuleType("torchmcubes")
    mc.marching_cubes = marching_cubes
    sys.modules["torchmcubes"] = mc
    rb = types.ModuleType("rembg")
    rb.remove = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("rembg not installed (not needed)"))
    rb.new_session = lambda *a, **k: None
    sys.modules["rembg"] = rb


def _child(image_path: Path, out_path: Path, device: str, resolution: int, chunk: int) -> dict:
    import torch

    from .resources import peak_rss_mb

    sys.path.insert(0, str(THIRD_PARTY_DIR / "TripoSR"))
    _install_stubs()
    import tsr.models.tokenizers.image as tok_image
    from tsr.system import TSR

    # The image tokenizer only needs DINO's config.json - serve it from ./models (offline).
    local_dino = SETTINGS.triposr_dir / "dino-vitb16" / "config.json"
    tok_image.hf_hub_download = lambda repo_id, filename, **kw: str(local_dino)

    t0 = time.perf_counter()
    model = TSR.from_pretrained(str(SETTINGS.triposr_dir), config_name="config.yaml", weight_name="model.ckpt")
    model.renderer.set_chunk_size(chunk)
    model.to(device)
    t_load = time.perf_counter() - t0
    img = Image.open(image_path).convert("RGB")
    with torch.no_grad():
        codes = model([img], device=device)
        meshes = model.extract_mesh(codes, has_vertex_color=False, resolution=resolution)
    mesh = meshes[0]
    # orientation of skimage faces differs from torchmcubes: make the volume positive
    if mesh.volume < 0:
        mesh.invert()
    mesh.export(out_path)
    return {
        "mesh": str(out_path),
        "seconds_total": time.perf_counter() - t0,
        "seconds_load": t_load,
        "faces": int(len(mesh.faces)),
        "watertight": bool(mesh.is_watertight),
        "peak_rss_mb": peak_rss_mb(),
        "resolution": resolution,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--resolution", type=int, default=128)
    ap.add_argument("--chunk-size", type=int, default=4096)
    a = ap.parse_args()
    print(json.dumps(_child(Path(a.image), Path(a.out), a.device, a.resolution, a.chunk_size)), flush=True)


if __name__ == "__main__":
    main()
