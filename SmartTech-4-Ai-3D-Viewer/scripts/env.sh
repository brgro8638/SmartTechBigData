# Source this file (". scripts/env.sh") before running uv / the app / ollama.
# WHY: every cache and model download is redirected INTO the project folder so that
# deleting the folder after the exam really removes everything (no hidden GBs in ~/.cache).
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
export PROJECT_ROOT
# .venv/bin FIRST: otherwise `streamlit`, `python` and `pytest` resolve to another Python
# installation (e.g. Anaconda) that lacks this project's packages.
export VIRTUAL_ENV="$PROJECT_ROOT/.venv"
export PATH="$VIRTUAL_ENV/bin:$PROJECT_ROOT/.tools/uv/bin:$PROJECT_ROOT/.tools/ollama:$PATH"
# Anaconda's conda activation may set this; it would make Python look at the wrong install.
unset PYTHONHOME
export UV_CACHE_DIR="$PROJECT_ROOT/.cache/uv"
export HF_HOME="$PROJECT_ROOT/.cache/huggingface"
export TORCH_HOME="$PROJECT_ROOT/.cache/torch"
export MPLCONFIGDIR="$PROJECT_ROOT/.cache/matplotlib"
export OLLAMA_MODELS="$PROJECT_ROOT/models/ollama"
# Never build SAM2's optional CUDA extension (no NVIDIA GPU on a Mac).
export SAM2_BUILD_CUDA=0
# Let PyTorch fall back to CPU for the few ops that MPS does not implement yet.
export PYTORCH_ENABLE_MPS_FALLBACK=1
