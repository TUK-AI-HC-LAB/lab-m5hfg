#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PATH=/home/test/simple3d-native-env/bin:/home/test/simple3d-native-toolkit/bin:$PATH
export CUDA_HOME=/home/test/simple3d-native-toolkit
export CC=/home/test/simple3d-native-toolkit/bin/x86_64-conda-linux-gnu-cc
export CXX=/home/test/simple3d-native-toolkit/bin/x86_64-conda-linux-gnu-c++
export CUDAHOSTCXX=$CXX TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=2
export LD_LIBRARY_PATH=/home/test/simple3d-native-toolkit/lib:/home/test/simple3d-env/system-libs/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd /mnt/c/Users/test/Desktop/Codex/Project/r3d-ad
exec /home/test/simple3d-native-env/bin/python -u "$HERE/run_minishift_r3dad_adapter.py" "$@"
