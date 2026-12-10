#!/usr/bin/env bash
# Offline Git-Replacement Release Generator
# Produces self-contained metadata so offline ZIP deliveries (without .git/)
# retain full traceability, integrity verification, and patch-level diffs.
#
# Usage:
#   ./scripts/make_release_bundle.sh <VERSION> [PREV_TAG] [TARGET_REF]
# Examples:
#   ./scripts/make_release_bundle.sh v5.0 v4.0
#   ./scripts/make_release_bundle.sh v4.0 v3.1-baseline v4.0
set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <VERSION> [PREV_TAG] [TARGET_REF]" >&2
    exit 1
fi

VER="$1"
PREV="${2:-}"
REF="${3:-HEAD}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

OUT_DIR="releases/${VER}"
mkdir -p "${OUT_DIR}"

COMMIT_SHA="$(git rev-parse "${REF}")"
SHORT_SHA="$(git rev-parse --short "${REF}")"
BRANCH="$(git rev-parse --abbrev-ref HEAD)"
BUILD_DATE="$(date -u '+%Y-%m-%d %H:%M:%S UTC')"

CORE_FILES=(
    src/platform_arch.hpp
    src/simd_kernels.hpp
    src/solve_plan.hpp
    src/iter_refine.hpp
    include/NcsLdlExtRefine.h
    src/ncs_ext_backsolve.cpp
    src/exports.map
    build.sh
)

# 1. Generate verifiable SHA256SUMS for the current HEAD release (verifiable via `sha256sum -c`)
SUM_FILE="${OUT_DIR}/SHA256SUMS"
if [[ "${REF}" == "HEAD" ]]; then
    sha256sum "${CORE_FILES[@]}" > "${SUM_FILE}"
fi

# 2. Generate unified diff patch for core delivery files if PREV tag exists
PATCH_FILE="${OUT_DIR}/diff_from_${PREV}.patch"
if [[ -n "${PREV}" ]] && git rev-parse --verify --quiet "${PREV}^{commit}" >/dev/null; then
    git diff "${PREV}..${REF}" -- src/ build.sh > "${PATCH_FILE}"
fi

# 3. Generate per-release RELEASE_MANIFEST.md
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
    if [[ -f "${SUM_FILE}" ]]; then
        echo "## 2. Core Delivery Checksums (\`sha256sum -c ${SUM_FILE}\`)"
        echo '```text'
        cat "${SUM_FILE}"
        echo '```'
        echo ""
    fi
    if [[ -n "${PREV}" ]] && git rev-parse --verify --quiet "${PREV}^{commit}" >/dev/null; then
        echo "## 3. Changed Files Summary (\`${PREV}..${VER}\`)"
        echo '```text'
        git diff --stat "${PREV}..${REF}" -- src/ build.sh bench/
        echo '```'
        echo ""
        echo "## 4. Commit History (\`${PREV}..${VER}\`)"
        echo '```text'
        git log --no-color --stat --date=short --pretty=format:"%h %ad %an — %s" "${PREV}..${REF}"
        echo '```'
        echo ""
        echo "## 5. Offline Patch"
        echo "- Unified core diff saved at: \`${PATCH_FILE}\`"
    else
        echo "## 3. Commit Snapshot"
        echo '```text'
        git log -n 5 --no-color --stat --date=short --pretty=format:"%h %ad %an — %s" "${REF}"
        echo '```'
    fi
} > "${MANIFEST}"

# 4. When generating for HEAD, refresh top-level VERSION and full releases/GIT_HISTORY.md
if [[ "${REF}" == "HEAD" ]]; then
    printf "%s (%s)\n" "${VER}" "${SHORT_SHA}" > VERSION

    HIST_FILE="releases/GIT_HISTORY.md"
    {
        echo "# Offline Git History Snapshot"
        echo ""
        echo "> Auto-generated at ${BUILD_DATE} from branch \`${BRANCH}\` (\`${SHORT_SHA}\`) so offline ZIP recipients can inspect full project history without \`.git/\`."
        echo ""
        echo "## Version Tags"
        echo '```text'
        git for-each-ref --sort=-creatordate --format='%(refname:short) | %(objectname:short) | %(creatordate:short) | %(subject)' refs/tags
        echo '```'
        echo ""
        echo "## Full Commit Graph & File Stats"
        echo '```text'
        git log --graph --decorate --stat --no-color --date=short --pretty=format:"%h %ad %an%d — %s" HEAD
        echo '```'
    } > "${HIST_FILE}"
    echo "[OK] Updated VERSION and ${HIST_FILE}"
fi

echo "[OK] Generated ${MANIFEST}"
if [[ -n "${PREV}" && -f "${PATCH_FILE}" ]]; then echo "[OK] Generated ${PATCH_FILE} ($(wc -l < "${PATCH_FILE}") lines)"; fi
