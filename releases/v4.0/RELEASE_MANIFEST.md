# Release Manifest — v4.0

> Auto-generated for offline ZIP delivery (no `.git` directory required).

## 1. Version Identity
- **Version**: `v4.0`
- **Commit**: `008eab848296575a6094e8dad6783a082ee78878` (`008eab8`)
- **Branch**: `main`
- **Previous Baseline**: `v3.1-baseline`
- **Generated At**: 2026-12-08 11:03:59 UTC

## 3. Changed Files Summary (`v3.1-baseline..v4.0`)
```text
 build.sh                  |   24 +-
 src/exports.map           |    1 +
 src/iter_refine.hpp       | 1075 +++++++++++++++
 src/ncs_ext_backsolve.cpp | 2879 +-------------------------------------
 src/platform_arch.hpp     |  530 +++++++
 src/simd_kernels.hpp      | 3361 +++++++++++++++++++++++++++++++++++++++++++++
 src/solve_plan.hpp        | 1538 +++++++++++++++++++++
 7 files changed, 6593 insertions(+), 2815 deletions(-)
```

## 4. Commit History (`v3.1-baseline..v4.0`)
```text
3b8c78e 2026-12-07 lx — Merge branch 'feat/v4-portable-refine': v4.0 cross-arch portable SIMD/topology & iterative refinement
8c36177 2026-12-07 lx — bench & docs(v4.0): archive worker01 multi-ISA and iterative refinement benchmarks and update logs
 .gitignore                        |   2 +
 CHANGELOG.md                      |  44 ++-
 benchmark_v4_suite.cpp            | 566 ++++++++++++++++++++++++++++++++++++++
 docs/EXPERIMENT_LOG.md            |  36 +++
 logs/v4_isa_nrhs17_worker01.csv   |  25 ++
 logs/v4_isa_nrhs1_worker01.csv    |  31 +++
 logs/v4_refine_nrhs1_worker01.csv |  37 +++
 logs/v4_refine_nrhs3_worker01.csv |  22 ++
 run_v4_bench.py                   |  82 ++++++
 9 files changed, 834 insertions(+), 11 deletions(-)

e7858a2 2026-12-07 lx — feat(v4): cross-arch SIMD dispatch (AVX512/AVX2/SVE/NEON/Scalar), adaptive topology, and dual-channel iterative refinement
 build.sh                    |   24 +-
 include/NcsLdlExtRefine.h   |  193 +++
 src/exports.map             |    1 +
 src/iter_refine.hpp         | 1075 ++++++++++++++
 src/ncs_ext_backsolve.cpp   | 2879 +-----------------------------------
 src/platform_arch.hpp       |  530 +++++++
 src/simd_kernels.hpp        | 3361 +++++++++++++++++++++++++++++++++++++++++++
 src/solve_plan.hpp          | 1538 ++++++++++++++++++++
 test_v4_portable_refine.cpp |  554 +++++++
 9 files changed, 7340 insertions(+), 2815 deletions(-)

796d43f 2026-12-07 lx — docs: establish v4 branch, changelog, and ablation/refinement audit logs
 .gitignore                      |   9 +-
 CHANGELOG.md                    |  17 +++
 docs/EXPERIMENT_LOG.md          |  23 ++++
 logs/ablation_v3_1_worker01.csv | 297 ++++++++++++++++++++++++++++++++++++++++
 4 files changed, 344 insertions(+), 2 deletions(-)
```

## 5. Offline Patch
- Unified core diff saved at: `releases/v4.0/diff_from_v3.1-baseline.patch`
