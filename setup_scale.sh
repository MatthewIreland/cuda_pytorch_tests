#!/usr/bin/env bash
#
# setup_scale.sh -- create a clean virtual environment from scratch and install
# everything needed to run the examples and tests with SCALE.
#
# Usage:
#   ./setup_scale.sh WORKDIR PATH_TO_SCALE GPU_ARCH
#
# Environment variables:
#   VENV  Virtualenv directory (default: .venv)
#
set -euo pipefail
cd "$(dirname "$0")"
PROJECT_DIR="$(pwd)"

if [ "$#" -ne 3 ]; then
    echo "Usage: $0 WORKDIR PATH_TO_SCALE GPU_ARCH" >&2
    exit 1
fi

mkdir -p "$1"
WORKDIR="$(realpath "$1")"
SCALE_DIR="$(realpath "$2")"
GPU_ARCH="$3"
SCALE_VALIDATION="$WORKDIR/scale-validation"
RUN_DIR="$WORKDIR/pytorch"
VENV="${VENV:-.venv}"

if [ ! -f "$SCALE_DIR/bin/scaleenv" ]; then
    echo "ERROR: '$SCALE_DIR' is not a SCALE installation." >&2
    exit 1
fi

# Start from a clean slate.
if [ -d "$VENV" ] || [ -L "$VENV" ]; then
    echo "==> Removing existing virtualenv at $VENV"
    rm -rf "$VENV"
fi

echo "==> Cloning scale-validation"
rm -rf "$SCALE_VALIDATION"
git clone --branch master \
    https://github.com/spectral-compute/scale-validation.git \
    "$SCALE_VALIDATION"
git -C "$SCALE_VALIDATION" checkout f70bc3ea

echo "==> Building torch + torchvision with SCALE"
rm -rf "$RUN_DIR"
mkdir -p "$RUN_DIR"

# Match the environment established by scale-validation/test.sh.
source "$SCALE_DIR/bin/scaleenv" "$GPU_ARCH"
export NVCC_PREPEND_FLAGS="-fdiagnostics-color=always"
export CXXFLAGS="-fdiagnostics-color=always"
export CFLAGS="-fdiagnostics-color=always"
export CMAKE_COLOR_DIAGNOSTICS=ON
export MAKEFLAGS="-O -k"
export TEST_GPU_ARCH="$GPU_ARCH"

(
    cd "$RUN_DIR"
    for phase in \
        00-clone.sh \
        01-patch-pytorch.sh \
        02-copy-pytorch.sh \
        03-build-pytorch.sh \
        04-build-torchvision.sh
    do
        echo "--------------- Executing $phase ---------------"
        "$SCALE_VALIDATION/pytorch/$phase"
        if [ "$phase" = 01-patch-pytorch.sh ]; then
            git -C pytorch apply "$PROJECT_DIR/patches/assert_fail.patch"
        fi
    done
)

BUILT_VENV="$RUN_DIR/pytorch/.venv"

# The runners activate this environment in a fresh process, so arrange for
# SCALE's runtime environment to be restored at the same time.
printf '\nsource %q %q\n' \
    "$SCALE_DIR/bin/scaleenv" "$GPU_ARCH" >> "$BUILT_VENV/bin/activate"

ln -s "$BUILT_VENV" "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"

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
        "An AMD GPU + working driver are required, and\n"
        "torch must be a SCALE-built CUDA build. This project has no CPU "
        "fallback by design.",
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
