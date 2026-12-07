#!/usr/bin/env bash
# One-shot environment setup. Everything ends up inside the project folder.
set -euo pipefail
. "$(dirname "$0")/env.sh"
cd "$PROJECT_ROOT"

# 1) uv itself (pip wheel, because Homebrew would compile rust+llvm on this macOS version)
if [ ! -x .tools/uv/bin/uv ]; then
  python3.11 -m pip install --quiet --target .tools/uv uv
fi

# 2) virtual environment on the system Python 3.11 (avoids downloading another Python)
if [ ! -d .venv ]; then
  uv venv --python "$(command -v python3.11)" .venv
fi
uv pip install --python .venv/bin/python -e .

# 3) SAM2 from the official repo. --no-build-isolation reuses the torch we already have
#    instead of downloading a second copy into a temporary build environment.
uv pip install --python .venv/bin/python --no-build-isolation --no-deps \
  "SAM-2 @ git+https://github.com/facebookresearch/sam2.git"

# 4) TripoSR is not a pip package: shallow-clone its source (a few MB) into third_party/.
if [ ! -d third_party/TripoSR ]; then
  mkdir -p third_party
  git clone --depth 1 https://github.com/VAST-AI-Research/TripoSR.git third_party/TripoSR
  rm -rf third_party/TripoSR/.git
fi

# 5) model checkpoints (SAM2 tiny ~39 MB, TripoSR ~1.7 GB) into ./models
.venv/bin/python scripts/download_models.py "$@"
echo "Setup complete. Start the app with: . scripts/env.sh && streamlit run app/Home.py"
