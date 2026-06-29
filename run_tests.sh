#!/usr/bin/env bash
#
# run_tests.sh -- run the unit tests (which train on the GPU and check the
# accuracy/loss-vs-epoch curve).
#
# Any arguments are forwarded to pytest, e.g.:
#   ./run_tests.sh -k cnn
#   ./run_tests.sh tests/test_cuda.py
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

exec python -m pytest "$@"
