#!/usr/bin/env bash
set -euo pipefail
TOOLKIT=/home/test/simple3d-native-toolkit
export CUDA_HOME="$TOOLKIT" PATH="$TOOLKIT/bin:$PATH"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export LD_LIBRARY_PATH="$TOOLKIT/lib:/home/test/simple3d-env/system-libs/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd /mnt/c/Users/test/Desktop/Codex/Project/Real3D-AD
exec /home/test/simple3d-native-env/bin/python -u "$HERE/run_minishift_patchcore_adapter.py" "$@"
