"""Download model checkpoints into ./models (never into ~/.cache)."""
from __future__ import annotations

import argparse
import shutil
import ssl
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from recon3d.config import MODELS_DIR, SETTINGS  # noqa: E402  (sets HF_HOME first)

SAM2_URL = "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt"


def download(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"already present: {dest.relative_to(MODELS_DIR.parent)}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"downloading {url}")
    # python.org builds of Python ship without CA certificates; use certifi's bundle
    import certifi

    ctx = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(url, context=ctx) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    tmp.rename(dest)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-triposr", action="store_true")
    args = ap.parse_args()
    download(SAM2_URL, SETTINGS.sam2_checkpoint)
    if not args.skip_triposr:
        from huggingface_hub import hf_hub_download

        for name in ("config.yaml", "model.ckpt"):
            # local_dir puts the real file in ./models/triposr (no symlink into a cache)
            hf_hub_download("stabilityai/TripoSR", name, local_dir=SETTINGS.triposr_dir)
        # TripoSR builds its image encoder from this config (weights come from model.ckpt)
        hf_hub_download("facebook/dino-vitb16", "config.json", local_dir=SETTINGS.triposr_dir / "dino-vitb16")
    print("models ready in", MODELS_DIR)


if __name__ == "__main__":
    main()
