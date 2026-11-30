#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export CUDA_HOME=/home/test/simple3d-native-toolkit
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
exec /home/test/simple3d-native-env/bin/python -u "$HERE/pilot_simple3d_indexed_interpolation.py" "$@"
