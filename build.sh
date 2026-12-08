#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NCS_ROOT="${NCS_ROOT:-}"
if [[ -z "${NCS_ROOT}" ]]; then
    echo "[ERROR] Please set NCS_ROOT=/path/to/NCSolver.<version> before running build.sh" >&2
    exit 1
fi
CXX="${CXX:-g++}"
OPT_LEVEL="${OPT_LEVEL:-O3}"

TARGET_TRIPLE="$("${CXX}" -dumpmachine 2>/dev/null || uname -m)"
case "${TARGET_TRIPLE}" in
    x86_64*|amd64*)
        ARCH_FLAGS="-march=x86-64 -mtune=generic"
        ;;
    aarch64*|arm64*)
        ARCH_FLAGS="-march=armv8-a"
        ;;
    *)
        ARCH_FLAGS=""
        ;;
esac

# Strict C++17 + zero-warning contract (-Wall -Wextra -Werror)
# shellcheck disable=SC2086
"${CXX}" -std=c++17 "-${OPT_LEVEL}" -Wall -Wextra -Werror ${ARCH_FLAGS} ${EXTRA_CXXFLAGS:-} -pthread -fPIC -shared \
    -fvisibility=hidden \
    -Wl,--version-script="${SCRIPT_DIR}/src/exports.map" \
    -I"${SCRIPT_DIR}/include" \
    -I"${NCS_ROOT}/include" \
    "${SCRIPT_DIR}/src/ncs_ext_backsolve.cpp" \
    -o "${SCRIPT_DIR}/libncs_ext_backsolve.so"

echo "[OK] Built ${SCRIPT_DIR}/libncs_ext_backsolve.so (std=c++17, -${OPT_LEVEL}, target=${TARGET_TRIPLE}, arch_flags='${ARCH_FLAGS}')"
nm -D --defined-only "${SCRIPT_DIR}/libncs_ext_backsolve.so"
