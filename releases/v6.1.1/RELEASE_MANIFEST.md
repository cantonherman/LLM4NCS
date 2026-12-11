# Release Manifest — v6.1.1

> Auto-generated for offline ZIP delivery (no `.git` directory required).

## 1. Version Identity
- **Version**: `v6.1.1`
- **Commit**: `e1090a3076811de2925a7d4783ee00aab766f38a` (`e1090a3`)
- **Branch**: `main`
- **Previous Baseline**: `v6.1`
- **Generated At**: 2026-12-11 09:35:29 UTC

## 2. Core Delivery Checksums (`sha256sum -c releases/v6.1.1/SHA256SUMS`)
```text
7f76a8848efe460fed918cde590b86eb9d31406835d7a6ddeb05d752992fa704  src/platform_arch.hpp
e685cbc684dc02e276b6a1b14797fee3722d00fedf7add9135b7ccf9b7bec6f7  src/simd_kernels.hpp
14b717e78f1ea6c23aa0455982b3e7c54a5383045926fa898b67c8ace027b46f  src/solve_plan.hpp
0295a345e3bfd388f51e2f369f15f096269c59aea03dc6660a0e4bd85a1c4f43  src/iter_refine.hpp
a109bda4a612cc5ff9822941193de4fabe8e5a39573fae6941351b2f260ae1e5  include/NcsLdlExtRefine.h
5c7d692330ec76c2def11499147191f76f5051e675ba99ac0c72d436217efb0f  src/ncs_ext_backsolve.cpp
7aa84b0050894e28c834da40bf2916b7eb1f9e3e0d5ceba752abd9188564b350  src/exports.map
572a65b7f0e8179dc9129b0c98f182d9bd8fb4d2686cf2d635c17cc3cda7e047  build.sh
```

## 3. Changed Files Summary (`v6.1..v6.1.1`)
```text
 src/iter_refine.hpp | 59 ++++++++++++++++++++++++++++++++++-------------------
 1 file changed, 38 insertions(+), 21 deletions(-)
```

## 4. Commit History (`v6.1..v6.1.1`)
```text
e1090a3 2026-12-11 lx — fix(v6.1.1): purge legacy reserved[]/memset in NcsLdlExtRefine.h, guard singular rollback, and update full-pipeline integration report
 CHANGELOG.md              |  11 +++++
 README.md                 |   2 +-
 include/NcsLdlExtRefine.h |  82 ++++++--------------------------
 releases/v6.1.1/REPORT.md | 116 ++++++++++++++++++++++++++++++++++++++++++++++
 releases/v6.1/REPORT.md   |  12 ++---
 src/iter_refine.hpp       |  59 ++++++++++++++---------
 6 files changed, 186 insertions(+), 96 deletions(-)
```

## 5. Offline Patch
- Unified core diff saved at: `releases/v6.1.1/diff_from_v6.1.patch`
