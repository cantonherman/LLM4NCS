#!/usr/bin/env bash
# Generate offline-friendly release metadata inside releases/<VERSION>/
# Compensates for missing .git/ history when delivering via GitHub ZIP download.
#
# Usage:
#   ./scripts/make_release_bundle.sh <VERSION> [PREV_TAG]
# Example:
#   ./scripts/make_release_bundle.sh v5.0 v4.0
set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <VERSION> [PREV_TAG]" >&2
    exit 1
fi

VER="$1"
PREV="${2:-}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

OUT_DIR="releases/${VER}"
mkdir -p "${OUT_DIR}"

COMMIT_SHA="$(git rev-parse HEAD)"
SHORT_SHA="$(git rev-parse --short HEAD)"
BRANCH="$(git rev-parse --abbrev-ref HEAD)"
BUILD_DATE="$(date -u '+%Y-%m-%d %H:%M:%S UTC')"

# Generate unified diff patch for core delivery files if PREV tag exists
PATCH_FILE="${OUT_DIR}/diff_from_${PREV}.patch"
if [[ -n "${PREV}" ]] && git rev-parse --verify --quiet "${PREV}^{commit}" >/dev/null; then
    git diff "${PREV}..HEAD" -- src/platform_arch.hpp src/simd_kernels.hpp src/solve_plan.hpp src/ncs_ext_backsolve.cpp src/exports.map build.sh > "${PATCH_FILE}"
fi

MANIFEST="${OUT_DIR}/RELEASE_MANIFEST.md"
{
    echo "# Release Manifest — ${VER}"
    echo ""
    echo "> Auto-generated for offline ZIP delivery (no \`.git\` directory required)."
    echo ""
    echo "## 1. Version Identity"
    echo "- **Version**: \`${VER}\`"
    echo "- **Commit**: \`${COMMIT_SHA}\` (\`${SHORT_SHA}\`)"
    echo "- **Branch**: \`${BRANCH}\`"
    echo "- **Previous Baseline**: \`${PREV:-N/A}\`"
    echo "- **Generated At**: ${BUILD_DATE}"
    echo ""
    echo "## 2. Core Delivery Checksums (SHA-256)"
    echo '```text'
    sha256sum src/platform_arch.hpp src/simd_kernels.hpp src/solve_plan.hpp src/ncs_ext_backsolve.cpp src/exports.map build.sh
    echo '```'
    echo ""
    if [[ -n "${PREV}" ]] && git rev-parse --verify --quiet "${PREV}^{commit}" >/dev/null; then
        echo "## 3. Changed Files Summary (\`${PREV}..HEAD\`)"
        echo '```text'
        git diff --stat "${PREV}..HEAD" -- src/ build.sh bench/
        echo '```'
        echo ""
        echo "## 4. Commit History (\`${PREV}..HEAD\`)"
        echo '```text'
        git log --no-color --stat --date=short --pretty=format:"%h %ad %an — %s" "${PREV}..HEAD"
        echo '```'
        echo ""
        echo "## 5. Offline Patch"
        echo "- Core code diff saved at: \`releases/${VER}/diff_from_${PREV}.patch\`"
    else
        echo "## 3. Recent Commit History"
        echo '```text'
        git log -n 10 --no-color --date=short --pretty=format:"%h %ad %an — %s"
        echo '```'
    fi
} > "${MANIFEST}"

echo "[OK] Generated ${MANIFEST}"
[[ -f "${PATCH_FILE}" ]] && echo "[OK] Generated ${PATCH_FILE} ($(wc -l < "${PATCH_FILE}") lines)"
