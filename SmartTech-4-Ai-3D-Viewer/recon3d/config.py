"""Central settings, loaded once from the project-local ``.env``."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / ".cache"
MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
THIRD_PARTY_DIR = PROJECT_ROOT / "third_party"

# override=False: a value already exported in the shell wins over .env (useful for tests).
load_dotenv(PROJECT_ROOT / ".env", override=False)

# Redirect every library cache into the project (setdefault keeps explicit overrides).
os.environ.setdefault("HF_HOME", str(CACHE_DIR / "huggingface"))
os.environ.setdefault("TORCH_HOME", str(CACHE_DIR / "torch"))
os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIR / "matplotlib"))
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
# Hugging Face tokenizers spawn threads; disabling parallelism avoids fork warnings in Streamlit.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def _int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """Immutable snapshot of the configuration (read once at import time)."""

    llm_backend: str
    ollama_host: str
    ollama_model: str
    anthropic_model: str
    torch_device: str
    triposr_mc_resolution: int
    triposr_chunk_size: int
    llm_image_size: int

    @property
    def anthropic_key_present(self) -> bool:
        # We only ever report presence, never the key itself.
        return bool(os.environ.get("ANTHROPIC_API_KEY", "").strip())

    @property
    def sam2_checkpoint(self) -> Path:
        return MODELS_DIR / "sam2" / "sam2.1_hiera_tiny.pt"

    @property
    def sam2_config(self) -> str:
        # Name of the hydra config shipped inside the sam2 package.
        return "configs/sam2.1/sam2.1_hiera_t.yaml"

    @property
    def triposr_dir(self) -> Path:
        return MODELS_DIR / "triposr"


def load_settings() -> Settings:
    return Settings(
        llm_backend=os.environ.get("LLM_BACKEND", "ollama").strip().lower(),
        ollama_host=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"),
        ollama_model=os.environ.get("OLLAMA_MODEL", "qwen2.5vl:3b"),
        anthropic_model=os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5"),
        torch_device=os.environ.get("TORCH_DEVICE", "auto").strip().lower(),
        triposr_mc_resolution=_int("TRIPOSR_MC_RESOLUTION", 128),
        triposr_chunk_size=_int("TRIPOSR_CHUNK_SIZE", 4096),
        llm_image_size=_int("LLM_IMAGE_SIZE", 384),
    )


SETTINGS = load_settings()

for _d in (CACHE_DIR, MODELS_DIR, OUTPUTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)
