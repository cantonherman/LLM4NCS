# Release Manifest — v5.2

> Auto-generated for offline ZIP delivery (no `.git` directory required).

## 1. Version Identity
- **Version**: `v5.2`
- **Commit**: `7f3b13082f55c2c01977cc5f6d1a16c5d8106847` (`7f3b130`)
- **Branch**: `main`
- **Previous Baseline**: `v5.1`
- **Generated At**: 2026-12-10 05:38:09 UTC

## 2. Core Delivery Checksums (`sha256sum -c releases/v5.2/SHA256SUMS`)
```text
bcd686ed63a6df198f44b2714b9b1b3a7695b212b756a2a69690896e7347bb38  src/platform_arch.hpp
08e8fad9bd619f4f61da3deef16aef750660624f04418645cf576853f24be7fb  src/simd_kernels.hpp
1047448ee0e3ef8858290eb40928a81a67e2f3aa61a0c006feee7bc472bb4d66  src/solve_plan.hpp
4f705dbbc339417082a84723aaf89520e1bcd9cf0441a046fdc997657baa46fa  src/ncs_ext_backsolve.cpp
7aa84b0050894e28c834da40bf2916b7eb1f9e3e0d5ceba752abd9188564b350  src/exports.map
572a65b7f0e8179dc9129b0c98f182d9bd8fb4d2686cf2d635c17cc3cda7e047  build.sh
```

## 3. Changed Files Summary (`v5.1..v5.2`)
```text
 src/platform_arch.hpp |  286 +++++++--
 src/simd_kernels.hpp  | 1562 +++++++++++++++++++++++++++++++++++++------------
 src/solve_plan.hpp    |  237 +++++---
 3 files changed, 1590 insertions(+), 495 deletions(-)
```

## 4. Commit History (`v5.1..v5.2`)
```text
7f3b130 2026-12-10 lx — Merge feat/v5.2-dense-numa-stability: release v5.2
73c1c9d 2026-12-10 lx — docs(v5.2): archive worker02 A/B logs, update CHANGELOG/EXPERIMENT_LOG/README and add releases/v5.2/REPORT.md
 CHANGELOG.md                           | 37 +++++++++++++
 README.md                              | 31 ++++++-----
 docs/EXPERIMENT_LOG.md                 | 61 +++++++++++++++++++++
 logs/v5.2/ab17_16t_r1_worker02.csv     | 20 +++++++
 logs/v5.2/ab7_multiconfig_worker02.csv | 64 +++++++++++++++++++++++
 logs/v5.2/ga19_reverify_worker02.csv   | 10 ++++
 releases/v5.2/REPORT.md                | 96 ++++++++++++++++++++++++++++++++++
 7 files changed, 305 insertions(+), 14 deletions(-)

2168906 2026-12-10 lx — feat(v5.2): L1-tiled col-outer L21, STLF-free L21^T, ARM64 isb/4-NUMA stability & weighted bigNodes
 src/platform_arch.hpp |  286 +++++++--
 src/simd_kernels.hpp  | 1562 +++++++++++++++++++++++++++++++++++++------------
 src/solve_plan.hpp    |  237 +++++---
 3 files changed, 1590 insertions(+), 495 deletions(-)
```

## 5. Offline Patch
- Unified core diff saved at: `releases/v5.2/diff_from_v5.1.patch`
