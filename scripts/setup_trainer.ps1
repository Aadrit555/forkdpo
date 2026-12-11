param(
    [string]$PythonVersion = "3.12",
    [string]$TorchIndex = "https://download.pytorch.org/whl/cu126"
)

$ErrorActionPreference = "Stop"

Write-Host "Creating Python $PythonVersion venv at python/trainer/.venv..."
uv venv python/trainer/.venv --python $PythonVersion

Write-Host "Installing PyTorch from $TorchIndex..."
uv pip install --python python/trainer/.venv/Scripts/python.exe --index-url $TorchIndex torch

Write-Host "Installing forkdpo-trainer and forkdpo SDK..."
uv pip install --python python/trainer/.venv/Scripts/python.exe -e "python/trainer[dev]" -e "python/sdk[dev]"

Write-Host "Setup complete. Run 'cargo run -p forkdpo-cli -- doctor' to verify."
