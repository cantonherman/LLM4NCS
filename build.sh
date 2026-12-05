#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NCS_ROOT="${NCS_ROOT:-/home/lx/NCSolver.3.7.1.openmpi.linux.x86_64}"

g++ -std=c++20 -O3 -march=znver4 -mtune=znver4 -pthread -fPIC -shared \
    -fvisibility=hidden \
    -Wl,--version-script="${SCRIPT_DIR}/src/exports.map" \
    -I"${NCS_ROOT}/include" \
    "${SCRIPT_DIR}/src/ncs_ext_backsolve.cpp" \
    -o "${SCRIPT_DIR}/libncs_ext_backsolve.so"

echo "[OK] Built ${SCRIPT_DIR}/libncs_ext_backsolve.so"
nm -D --defined-only "${SCRIPT_DIR}/libncs_ext_backsolve.so"
