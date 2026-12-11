#!/usr/bin/env bash
set -euo pipefail

# Untested on Linux/macOS (mirrors scripts/setup_trainer.ps1).
PYTHON_VERSION="${1:-3.12}"
TORCH_INDEX="${2:-https://download.pytorch.org/whl/cpu}"

echo "Creating Python ${PYTHON_VERSION} venv at python/trainer/.venv..."
uv venv python/trainer/.venv --python "${PYTHON_VERSION}"

echo "Installing PyTorch from ${TORCH_INDEX}..."
uv pip install --python python/trainer/.venv/bin/python --index-url "${TORCH_INDEX}" torch

echo "Installing forkdpo-trainer and forkdpo SDK..."
uv pip install --python python/trainer/.venv/bin/python -e "python/trainer[dev]" -e "python/sdk[dev]"

echo "Setup complete. Run 'cargo run -p forkdpo-cli -- doctor' to verify."
