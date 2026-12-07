#!/usr/bin/env bash
# Start the project-local Ollama server (models live in ./models/ollama, see env.sh).
# OLLAMA_MAX_LOADED_MODELS=1 / OLLAMA_NUM_PARALLEL=1: never more than one model in RAM.
set -euo pipefail
. "$(dirname "$0")/env.sh"
export OLLAMA_MAX_LOADED_MODELS=1
export OLLAMA_NUM_PARALLEL=1
exec "$PROJECT_ROOT/.tools/ollama/ollama" serve
