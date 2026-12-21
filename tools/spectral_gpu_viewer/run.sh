#!/usr/bin/env bash
# Launch the experimental spectral GPU viewer with the CUDA libraries of the
# MX110 venv and Mesa's D3D12 driver (otherwise WSLg renders with llvmpipe on
# the CPU). Arguments are passed through, e.g. `run.sh list`, `run.sh compare`.
set -euo pipefail
VENV=${SPECTRAL_VIEWER_VENV:-$HOME/.venvs/ben2-viewer}
SP=$("$VENV/bin/python" -c "import cupy,os;print(os.path.dirname(os.path.dirname(cupy.__file__)))")
for d in "$SP"/nvidia/*/lib; do LD_LIBRARY_PATH="$d:${LD_LIBRARY_PATH:-}"; done
export LD_LIBRARY_PATH GALLIUM_DRIVER=${GALLIUM_DRIVER:-d3d12}
exec "$VENV/bin/python" -u "$(dirname "$0")/spectral_gpu_viewer.py" "$@"
