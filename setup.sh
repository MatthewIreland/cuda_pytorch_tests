#!/usr/bin/env bash
#
# setup.sh -- create a clean virtual environment from scratch and install
# everything needed to run the examples and tests.
#
# Usage:
#   ./setup.sh
#
# Environment variables:
#   PYTHON           Python interpreter to use (default: python3)
#   VENV             Virtualenv directory (default: .venv)
#   TORCH_INDEX_URL  PyTorch wheel index. Default targets CUDA 12.8, which
#                    supports Blackwell / sm_120 GPUs (RTX 50-series). Override
#                    for a different CUDA version, e.g.
#                    https://download.pytorch.org/whl/cu126
#
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3}"
VENV="${VENV:-.venv}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"

echo "==> Using interpreter: $("$PYTHON" --version 2>&1) ($PYTHON)"

# Start from a clean slate.
if [ -d "$VENV" ]; then
    echo "==> Removing existing virtualenv at $VENV"
    rm -rf "$VENV"
fi

echo "==> Creating virtualenv at $VENV"
"$PYTHON" -m venv "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"

echo "==> Upgrading pip"
python -m pip install --upgrade pip

echo "==> Installing torch + torchvision from $TORCH_INDEX_URL"
python -m pip install torch torchvision --index-url "$TORCH_INDEX_URL"

echo "==> Installing remaining requirements"
python -m pip install -r requirements.txt

echo "==> Verifying the CUDA build of PyTorch"
python - <<'PY'
import sys
import torch

print("torch:", torch.__version__)
print("torch CUDA:", torch.version.cuda)
if not torch.cuda.is_available():
    print(
        "\nERROR: torch.cuda.is_available() is False.\n"
        "A GPU + working NVIDIA driver are required (check `nvidia-smi`), and\n"
        "torch must be a CUDA build. This project has no CPU fallback by design.",
        file=sys.stderr,
    )
    sys.exit(1)

i = torch.cuda.current_device()
major, minor = torch.cuda.get_device_capability(i)
print("GPU:", torch.cuda.get_device_name(i), f"(sm_{major}{minor})")
print("arch list:", torch.cuda.get_arch_list())
# Exercise a real CUDA kernel as a final sanity check.
x = torch.randn(1024, 1024, device="cuda")
torch.cuda.synchronize()
assert (x @ x).is_cuda
print("\nCUDA is working. Setup complete.")
PY

echo
echo "==> Done. Activate with:  source $VENV/bin/activate"
echo "    Plot a graph with:    ./run_example.sh"
echo "    Run the tests with:   ./run_tests.sh"
