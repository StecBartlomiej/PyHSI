#!/usr/bin/env bash
# Run the test suite on CPU, then on GPU if one is available.
# Extra arguments are passed to pytest, e.g. scripts/test.sh -k vca
set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== CPU ==="
JAX_PLATFORMS=cpu pytest "$@"

if nvidia-smi -L &>/dev/null; then
    echo "=== GPU ==="
    JAX_PLATFORMS=cuda pytest "$@"
else
    echo "=== GPU: skipped (no GPU found) ==="
fi
