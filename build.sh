#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NCS_ROOT="${NCS_ROOT:-/home/lx/NCSolver.3.7.1.openmpi.linux.x86_64}"
CXX="${CXX:-g++}"

TARGET_TRIPLE="$("${CXX}" -dumpmachine 2>/dev/null || uname -m)"
case "${TARGET_TRIPLE}" in
    x86_64*|amd64*)
        # Portable x86-64 baseline; AVX2+FMA and AVX-512 micro-kernels are multi-versioned
        # via target pragmas and dispatched dynamically at runtime.
        ARCH_FLAGS="-march=x86-64 -mtune=generic"
        ;;
    aarch64*|arm64*)
        # Portable ARMv8-A baseline; ASIMD/NEON and SVE micro-kernels are dispatched dynamically.
        ARCH_FLAGS="-march=armv8-a"
        ;;
    *)
        ARCH_FLAGS=""
        ;;
esac

# shellcheck disable=SC2086
"${CXX}" -std=c++20 -O3 ${ARCH_FLAGS} ${EXTRA_CXXFLAGS:-} -pthread -fPIC -shared \
    -fvisibility=hidden \
    -Wl,--version-script="${SCRIPT_DIR}/src/exports.map" \
    -I"${SCRIPT_DIR}/include" \
    -I"${NCS_ROOT}/include" \
    "${SCRIPT_DIR}/src/ncs_ext_backsolve.cpp" \
    -o "${SCRIPT_DIR}/libncs_ext_backsolve.so"

echo "[OK] Built ${SCRIPT_DIR}/libncs_ext_backsolve.so (target=${TARGET_TRIPLE}, arch_flags='${ARCH_FLAGS}')"
nm -D --defined-only "${SCRIPT_DIR}/libncs_ext_backsolve.so"
