#!/usr/bin/env bash
#
# run_example.sh -- train the MNIST models on the GPU and produce a graph of
# accuracy & loss vs epoch.
#
# Any arguments are forwarded to scripts/plot_training.py, e.g.:
#   ./run_example.sh --model cnn --epochs 20
#   ./run_example.sh --output artifacts/my_curve.png
#
set -euo pipefail
cd "$(dirname "$0")"

VENV="${VENV:-.venv}"
if [ ! -d "$VENV" ]; then
    echo "ERROR: virtualenv '$VENV' not found. Run ./setup.sh first." >&2
    exit 1
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"

exec python scripts/plot_training.py "$@"
