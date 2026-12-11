# Release Manifest — v6.1

> Auto-generated for offline ZIP delivery (no `.git` directory required).

## 1. Version Identity
- **Version**: `v6.1`
- **Commit**: `0f9a947d1ad2ed57ae4cdd86b99a396447b33910` (`0f9a947`)
- **Branch**: `main`
- **Previous Baseline**: `v6.0`
- **Generated At**: 2026-12-11 08:56:57 UTC

## 2. Core Delivery Checksums (`sha256sum -c releases/v6.1/SHA256SUMS`)
```text
7f76a8848efe460fed918cde590b86eb9d31406835d7a6ddeb05d752992fa704  src/platform_arch.hpp
e685cbc684dc02e276b6a1b14797fee3722d00fedf7add9135b7ccf9b7bec6f7  src/simd_kernels.hpp
14b717e78f1ea6c23aa0455982b3e7c54a5383045926fa898b67c8ace027b46f  src/solve_plan.hpp
e1513a7412a628a878dafbf1cc1b0133d97fdd6557054797d7ca0cff8c2409dc  src/iter_refine.hpp
0e0fb271ff13b3b9e9e2d64d19b7a7689773e18152da59b24c2746cb655e8db7  include/NcsLdlExtRefine.h
5c7d692330ec76c2def11499147191f76f5051e675ba99ac0c72d436217efb0f  src/ncs_ext_backsolve.cpp
7aa84b0050894e28c834da40bf2916b7eb1f9e3e0d5ceba752abd9188564b350  src/exports.map
572a65b7f0e8179dc9129b0c98f182d9bd8fb4d2686cf2d635c17cc3cda7e047  build.sh
```

## 3. Changed Files Summary (`v6.0..v6.1`)
```text
 src/iter_refine.hpp   |  10 +-
 src/platform_arch.hpp |  63 ++--
 src/simd_kernels.hpp  | 204 +++++++++++--
 src/solve_plan.hpp    | 779 ++++++++++++++++++++++++++++++++++++--------------
 4 files changed, 788 insertions(+), 268 deletions(-)
```

## 4. Commit History (`v6.0..v6.1`)
```text
0f9a947 2026-12-11 lx — Merge branch 'feat/v6.1-internal-x86-opt' into main (v6.1)
7b366f1 2026-12-11 lx — feat(v6.1): zero-fault cold re-Factorize, 16KB L1 dense SIMD, 2-NUMA localization & full-chip affinity/Roofline fixes
 CHANGELOG.md              |  30 ++
 README.md                 |   7 +-
 docs/EXPERIMENT_LOG.md    |  24 ++
 logs/v6.1/metis_w02.csv   |  16 +
 logs/v6.1/metis_w03.csv   |  58 ++++
 logs/v6.1/scotch_w03.csv  |  37 +++
 releases/v6.1/REPORT.md   | 180 +++++++++++
 src/iter_refine.hpp       |  10 +-
 src/platform_arch.hpp     |  63 ++--
 src/simd_kernels.hpp      | 204 ++++++++++--
 src/solve_plan.hpp        | 779 +++++++++++++++++++++++++++++++++-------------
 tests/test_v6_unit_ir.cpp |  34 ++
 12 files changed, 1173 insertions(+), 269 deletions(-)
```

## 5. Offline Patch
- Unified core diff saved at: `releases/v6.1/diff_from_v6.0.patch`
