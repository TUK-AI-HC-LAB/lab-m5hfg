#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec /home/test/simple3d-native-env/bin/python -u "$HERE/run_minishift_patchcore_12categories.py" "$@"
