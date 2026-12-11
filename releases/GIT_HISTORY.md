# Offline Git History Snapshot

> Auto-generated at 2026-12-11 09:35:29 UTC from branch `main` (`e1090a3`) so offline ZIP recipients can inspect full project history without `.git/`.

## Version Tags
```text
v6.1 | e89d420 | 2026-12-11 | LLM4NCS v6.1: Issue #1 cold-refac acceleration, dense SIMD micro-kernels, 2-NUMA localization & full-chip 32t fix
v6.0 | 692baa5 | 2026-12-10 | Release v6.0: Single-RHS Barrier-Free Dataflow DAG, Roofline L3 HybridGate & Subtree-Pipelined Solve+IR
v5.2 | db0ed1b | 2026-12-10 | Release v5.2: v5 wrap-up — L1-tiled dense L21, STLF-free L21^T, ARM64 4-NUMA stability & weighted top-tree scheduling
v5.1 | 9566b87 | 2026-12-09 | v5.1: zero-memset compliance, multi-NUMA unconstrained Auto affinity, 128-row pure-register AVX-512, unpredicated SVE, parallel permScale & balanced bigNodes
v5.0 | becb565 | 2026-12-08 | v5.0: C++17 zero-warning contract, NUMA-local Auto affinity, SVE & dense-panel tiling, SymbolicPlan reuse, balanced bigNodes
v4.0 | 008eab8 | 2026-12-07 | v4.0: Cross-architecture (x86_64 AVX512/AVX2 + ARM64 SVE/NEON + Scalar) adaptive solver & dual-channel iterative refinement
v3.1-baseline | 5ea95d7 | 2026-12-05 | v3.1: external LDL backsolve module with deterministic parallel mode
```

## Full Commit Graph & File Stats
```text
* e1090a3 2026-12-11 lx (HEAD -> main) — fix(v6.1.1): purge legacy reserved[]/memset in NcsLdlExtRefine.h, guard singular rollback, and update full-pipeline integration report| 
|  CHANGELOG.md              |  11 +++++
|  README.md                 |   2 +-
|  include/NcsLdlExtRefine.h |  82 ++++++-------------------------
|  releases/v6.1.1/REPORT.md | 116 ++++++++++++++++++++++++++++++++++++++++++++
|  releases/v6.1/REPORT.md   |  12 ++---
|  src/iter_refine.hpp       |  59 ++++++++++++++--------
|  6 files changed, 186 insertions(+), 96 deletions(-)

* b2e017d 2026-12-11 lx (tag: v6.1, origin/main) — chore(release): finalize v6.1 offline delivery bundle and SHA256SUMS| 
|  SHA256SUMS                         |    8 +-
|  VERSION                            |    2 +-
|  releases/GIT_HISTORY.md            |   36 +-
|  releases/v6.1/RELEASE_MANIFEST.md  |   53 +
|  releases/v6.1/SHA256SUMS           |    8 +
|  releases/v6.1/diff_from_v6.0.patch | 1846 ++++++++++++++++++++++++++++++++++
|  6 files changed, 1944 insertions(+), 9 deletions(-)

*   0f9a947 2026-12-11 lx — Merge branch 'feat/v6.1-internal-x86-opt' into main (v6.1)
|\  
| * 7b366f1 2026-12-11 lx (origin/feat/v6.1-internal-x86-opt, feat/v6.1-internal-x86-opt) — feat(v6.1): zero-fault cold re-Factorize, 16KB L1 dense SIMD, 2-NUMA localization & full-chip affinity/Roofline fixes
|/  |   
|    CHANGELOG.md              |  30 ++
|    README.md                 |   7 +-
|    docs/EXPERIMENT_LOG.md    |  24 ++
|    logs/v6.1/metis_w02.csv   |  16 +
|    logs/v6.1/metis_w03.csv   |  58 ++++
|    logs/v6.1/scotch_w03.csv  |  37 ++
|    releases/v6.1/REPORT.md   | 180 ++++++++++
|    src/iter_refine.hpp       |  10 +-
|    src/platform_arch.hpp     |  63 ++--
|    src/simd_kernels.hpp      | 204 +++++++++--
|    src/solve_plan.hpp        | 779 ++++++++++++++++++++++++++++++------------
|    tests/test_v6_unit_ir.cpp |  34 ++
|    12 files changed, 1173 insertions(+), 269 deletions(-)

* 6803996 2026-12-10 lx (tag: v6.0) — chore(release): add v6.0 offline delivery bundle, SHA256SUMS and manifest| 
|  SHA256SUMS                         |    8 +-
|  VERSION                            |    2 +-
|  releases/GIT_HISTORY.md            |   52 +-
|  releases/v6.0/RELEASE_MANIFEST.md  |   71 +
|  releases/v6.0/SHA256SUMS           |    8 +
|  releases/v6.0/diff_from_v5.2.patch | 3882 ++++++++++++++++++++++++++++++++++
|  6 files changed, 4015 insertions(+), 8 deletions(-)

*   19e029a 2026-12-10 lx — Merge branch 'feat/v6.0-dataflow-overlap' into main (v6.0)
|\  
| * b60a6ff 2026-12-10 lx (origin/feat/v6.0-dataflow-overlap, feat/v6.0-dataflow-overlap) — feat(v6.0): single-RHS dataflow DAG, Roofline L3 HybridGate, zero-atomic SpMV & subtree-pipelined Solve+IR
|/  |   
|    CHANGELOG.md                    |   46 +
|    README.md                       |  100 +-
|    bench/benchmark_v6_ir.cpp       |  298 +++++
|    bench/ir_shim.cpp               |   19 +
|    docs/EXPERIMENT_LOG.md          |   35 +
|    logs/v6.0/core19_t16_v52.csv    |   20 +
|    logs/v6.0/core19_t16_v60_o2.csv |   20 +
|    logs/v6.0/core19_t16_v60_o3.csv |   20 +
|    logs/v6.0/ir10_ab.csv           |   51 +
|    logs/v6.0/isa4_avx2_t16_v52.csv |    5 +
|    logs/v6.0/isa4_avx2_t16_v60.csv |    5 +
|    logs/v6.0/mrhs6_t16_n4_v52.csv  |    7 +
|    logs/v6.0/mrhs6_t16_n4_v60.csv  |    7 +
|    logs/v6.0/scale9_t16_d1_v52.csv |   10 +
|    logs/v6.0/scale9_t16_d1_v60.csv |   10 +
|    logs/v6.0/scale9_t32_d0_v52.csv |   10 +
|    logs/v6.0/scale9_t32_d0_v60.csv |   10 +
|    logs/v6.0/scale9_t32_d1_v52.csv |   10 +
|    logs/v6.0/scale9_t32_d1_v60.csv |   10 +
|    logs/v6.0/scale9_t8_d0_v52.csv  |   10 +
|    logs/v6.0/scale9_t8_d0_v60.csv  |   10 +
|    releases/v6.0/REPORT.md         |  129 +++
|    scripts/make_release_bundle.sh  |    2 +
|    src/iter_refine.hpp             | 1115 ++++++++++++++++++-
|    src/ncs_ext_backsolve.cpp       |   66 +-
|    src/platform_arch.hpp           |  218 +++-
|    src/solve_plan.hpp              | 2083 ++++++++++++++++++++++++++---------
|    tests/test_v6_unit_ir.cpp       |  505 +++++++++
|    28 files changed, 4245 insertions(+), 586 deletions(-)

* 71c3181 2026-12-10 lx (tag: v5.2) — chore(releases): generate v5.2 offline delivery bundle (VERSION, SHA256SUMS, RELEASE_MANIFEST.md, diff_from_v5.1.patch, GIT_HISTORY.md)| 
|  SHA256SUMS                         |    6 +-
|  VERSION                            |    2 +-
|  releases/GIT_HISTORY.md            |   36 +-
|  releases/v5.2/RELEASE_MANIFEST.md  |   51 +
|  releases/v5.2/SHA256SUMS           |    6 +
|  releases/v5.2/diff_from_v5.1.patch | 2681 ++++++++++++++++++++++++++++++++++
|  6 files changed, 2774 insertions(+), 8 deletions(-)

*   7f3b130 2026-12-10 lx — Merge feat/v5.2-dense-numa-stability: release v5.2
|\  
| * 73c1c9d 2026-12-10 lx (origin/feat/v5.2-dense-numa-stability, feat/v5.2-dense-numa-stability) — docs(v5.2): archive worker02 A/B logs, update CHANGELOG/EXPERIMENT_LOG/README and add releases/v5.2/REPORT.md| | 
| |  CHANGELOG.md                           | 37 ++++++++++++
| |  README.md                              | 31 +++++-----
| |  docs/EXPERIMENT_LOG.md                 | 61 +++++++++++++++++++
| |  logs/v5.2/ab17_16t_r1_worker02.csv     | 20 +++++++
| |  logs/v5.2/ab7_multiconfig_worker02.csv | 64 ++++++++++++++++++++
| |  logs/v5.2/ga19_reverify_worker02.csv   | 10 ++++
| |  releases/v5.2/REPORT.md                | 96 ++++++++++++++++++++++++++++++
| |  7 files changed, 305 insertions(+), 14 deletions(-)

| * 2168906 2026-12-10 lx — feat(v5.2): L1-tiled col-outer L21, STLF-free L21^T, ARM64 isb/4-NUMA stability & weighted bigNodes
|/  |   
|    src/platform_arch.hpp |  286 +++++++--
|    src/simd_kernels.hpp  | 1562 ++++++++++++++++++++++++++++++++++-----------
|    src/solve_plan.hpp    |  237 ++++---
|    3 files changed, 1590 insertions(+), 495 deletions(-)

* 0c2291e 2026-12-09 lx (tag: v5.1) — chore(releases): generate v5.1 offline delivery bundle (VERSION, SHA256SUMS, RELEASE_MANIFEST.md, diff_from_v5.0.patch, GIT_HISTORY.md)| 
|  SHA256SUMS                         |    3 +
|  VERSION                            |    2 +-
|  releases/GIT_HISTORY.md            |   44 +-
|  releases/v5.1/RELEASE_MANIFEST.md  |  118 +++
|  releases/v5.1/SHA256SUMS           |    6 +
|  releases/v5.1/diff_from_v5.0.patch | 1661 ++++++++++++++++++++++++++++++++++
|  6 files changed, 1831 insertions(+), 3 deletions(-)

* a300493 2026-12-09 lx — docs(v5.1): fix UTF-8 Chinese encoding in CHANGELOG/EXPERIMENT_LOG, update README and add releases/v5.1/REPORT.md| 
|  CHANGELOG.md            | 34 +++++++++++++++++++++++------
|  README.md               | 55 ++++++++++++++++++++++++++---------------------
|  docs/EXPERIMENT_LOG.md  | 17 ++++++++++++---
|  releases/v5.1/REPORT.md | 51 +++++++++++++++++++++++++++++++++++++++++++
|  4 files changed, 122 insertions(+), 35 deletions(-)

*   cf3b431 2026-12-09 lx — Merge fix/v5.1-x86-numa-regression: release v5.1
|\  
| * 77530a5 2026-12-09 lx (origin/fix/v5.1-x86-numa-regression, fix/v5.1-x86-numa-regression) — fix(v5.1): eliminate multi-NUMA & single-RHS regressions, zero-memset compliance, 128-row AVX-512, unpredicated SVE, parallel permScale
|/  |   
|    CHANGELOG.md                    |   9 +
|    SHA256SUMS                      |   3 +
|    docs/EXPERIMENT_LOG.md          |   6 +
|    logs/v5.1/ab16_16t_r1_v4.csv    |  17 +
|    logs/v5.1/ab16_16t_r1_v51.csv   |  17 +
|    logs/v5.1/det6_16t_v51.csv      |   7 +
|    logs/v5.1/mrhs6_16t_r17_v4.csv  |   7 +
|    logs/v5.1/mrhs6_16t_r17_v51.csv |   7 +
|    logs/v5.1/mrhs6_16t_r4_v4.csv   |   7 +
|    logs/v5.1/mrhs6_16t_r4_v51.csv  |   7 +
|    src/ncs_ext_backsolve.cpp       |   4 +-
|    src/platform_arch.hpp           |  60 ++-
|    src/simd_kernels.hpp            | 836 +++++++++++++++++-------------------
|    src/solve_plan.hpp              | 207 +++++++--
|    14 files changed, 671 insertions(+), 523 deletions(-)

* 3971020 2026-12-08 lx — chore(releases): complete offline git-replacement metadata (VERSION, GIT_HISTORY.md, SHA256SUMS, per-version manifests & diffs)| 
|  README.md                                   |    7 +-
|  VERSION                                     |    1 +
|  releases/GIT_HISTORY.md                     |  136 +
|  releases/v3.1/RELEASE_MANIFEST.md           |   34 +
|  releases/v4.0/RELEASE_MANIFEST.md           |   60 +
|  releases/v4.0/diff_from_v3.1-baseline.patch | 9507 +++++++++++++++++++++++++
|  releases/v5.0/RELEASE_MANIFEST.md           |   22 +-
|  releases/v5.0/SHA256SUMS                    |    6 +
|  scripts/make_release_bundle.sh              |   88 +-
|  9 files changed, 9830 insertions(+), 31 deletions(-)

* b899119 2026-12-08 lx — docs(releases): add unified offline delivery bundles under releases/ with manifest and diff patch| 
|  README.md                                         |   60 +-
|  .../v3.1/REPORT.md                                |    0
|  releases/v4.0/REPORT.md                           |  118 +
|  releases/v5.0/RELEASE_MANIFEST.md                 |   96 +
|  releases/v5.0/REPORT.md                           |   95 +
|  releases/v5.0/diff_from_v4.0.patch                | 2926 +++++++++++++++++++
|  scripts/make_release_bundle.sh                    |   76 +
|  7 files changed, 3347 insertions(+), 24 deletions(-)

* 2c99c2c 2026-12-08 lx — chore: reorganize repository layout, add README and fix v5.0 changelog/log formatting| 
|  .gitignore                                        | 13 +++-
|  CHANGELOG.md                                      | 58 ++++++++------
|  README.md                                         | 85 +++++++++++++++++++++
|  .../benchmark_runner.cpp                          |  0
|  .../benchmark_v4_suite.cpp                        |  0
|  check_accuracy.cpp => archive/check_accuracy.cpp  |  0
|  check_threads.cpp => archive/check_threads.cpp    |  0
|  harness.cpp => archive/harness.cpp                |  0
|  profile_tool.cpp => archive/profile_tool.cpp      |  0
|  .../run_all_benchmarks.py                         |  0
|  run_all_v3.py => archive/run_all_v3.py            |  0
|  run_v4_bench.py => archive/run_v4_bench.py        |  0
|  .../test_deterministic.cpp                        |  0
|  .../test_ext_module.cpp                           |  0
|  .../test_v4_portable_refine.cpp                   |  0
|  .../benchmark_v5_dual.cpp                         |  0
|  mtx_reader.hpp => bench/mtx_reader.hpp            |  0
|  run_v5_bench.py => bench/run_v5_bench.py          |  0
|  .../ACCEPTANCE_REPORT_v3.1.md                     |  0
|  docs/EXPERIMENT_LOG.md                            | 68 ++++++++---------
|  logs/{ => v3.1}/ablation_v3_1_worker01.csv        |  0
|  .../v3.1/acceptance_table_30.csv                  |  0
|  .../v3.1/results_30_worker01.csv                  |  0
|  .../v3.1/results_multirhs_worker01.csv            |  0
|  logs/{ => v4.0}/v4_isa_nrhs17_worker01.csv        |  0
|  logs/{ => v4.0}/v4_isa_nrhs1_worker01.csv         |  0
|  logs/{ => v4.0}/v4_refine_nrhs1_worker01.csv      |  0
|  logs/{ => v4.0}/v4_refine_nrhs3_worker01.csv      |  0
|  logs/v5.0/v5_core13_16t_r1.csv                    | 14 ----
|  logs/v5.0/v5_core16_16t_r1.csv                    |  2 -
|  30 files changed, 164 insertions(+), 76 deletions(-)

*   a12db54 2026-12-08 lx (tag: v5.0) — Merge feat/v5-dense-numa-symcache: release v5.0
|\  
| * c1d8208 2026-12-08 lx (origin/feat/v5-dense-numa-symcache, feat/v5-dense-numa-symcache) — feat(v5.0): C++17 strictness, NUMA-local affinity, SVE/dense/multi-RHS kernels, symbolic cache split & bigNodes parallelism
|/  |   
|    CHANGELOG.md                    |  18 +
|    benchmark_v5_dual.cpp           | 359 ++++++++++++++++
|    build.sh                        |  15 +-
|    docs/EXPERIMENT_LOG.md          |  16 +
|    logs/v5.0/v5_core13_16t_r1.csv  |  14 +
|    logs/v5.0/v5_core14_16t_r1.csv  |  15 +
|    logs/v5.0/v5_core16_16t_r1.csv  |   2 +
|    logs/v5.0/v5_fast6_16t_det1.csv |   7 +
|    logs/v5.0/v5_fast6_16t_r17.csv  |   7 +
|    logs/v5.0/v5_fast6_16t_r4.csv   |   7 +
|    logs/v5.0/v5_fast6_32t_r1.csv   |   7 +
|    logs/v5.0/v5_fast6_8t_r1.csv    |   7 +
|    mtx_reader.hpp                  |   2 +-
|    run_v5_bench.py                 | 107 +++++
|    src/exports.map                 |   1 -
|    src/ncs_ext_backsolve.cpp       |  66 +--
|    src/platform_arch.hpp           | 292 ++++++++++---
|    src/simd_kernels.hpp            | 826 +++++++++++++++++++++++++++++++----
|    src/solve_plan.hpp              | 832 ++++++++++++++++++++++++------------
|    19 files changed, 2118 insertions(+), 482 deletions(-)

*   3b8c78e 2026-12-07 lx (tag: v4.0) — Merge branch 'feat/v4-portable-refine': v4.0 cross-arch portable SIMD/topology & iterative refinement
|\  
| * 8c36177 2026-12-07 lx (origin/feat/v4-portable-refine, feat/v4-portable-refine) — bench & docs(v4.0): archive worker01 multi-ISA and iterative refinement benchmarks and update logs| | 
| |  .gitignore                        |   2 +
| |  CHANGELOG.md                      |  44 ++-
| |  benchmark_v4_suite.cpp            | 566 ++++++++++++++++++++++++++++++++++
| |  docs/EXPERIMENT_LOG.md            |  36 +++
| |  logs/v4_isa_nrhs17_worker01.csv   |  25 ++
| |  logs/v4_isa_nrhs1_worker01.csv    |  31 ++
| |  logs/v4_refine_nrhs1_worker01.csv |  37 +++
| |  logs/v4_refine_nrhs3_worker01.csv |  22 ++
| |  run_v4_bench.py                   |  82 +++++
| |  9 files changed, 834 insertions(+), 11 deletions(-)

| * e7858a2 2026-12-07 lx — feat(v4): cross-arch SIMD dispatch (AVX512/AVX2/SVE/NEON/Scalar), adaptive topology, and dual-channel iterative refinement| | 
| |  build.sh                    |   24 +-
| |  include/NcsLdlExtRefine.h   |  193 +++
| |  src/exports.map             |    1 +
| |  src/iter_refine.hpp         | 1075 +++++++++++++
| |  src/ncs_ext_backsolve.cpp   | 2879 +--------------------------------
| |  src/platform_arch.hpp       |  530 ++++++
| |  src/simd_kernels.hpp        | 3361 +++++++++++++++++++++++++++++++++++++++
| |  src/solve_plan.hpp          | 1538 ++++++++++++++++++
| |  test_v4_portable_refine.cpp |  554 +++++++
| |  9 files changed, 7340 insertions(+), 2815 deletions(-)

| * 796d43f 2026-12-07 lx — docs: establish v4 branch, changelog, and ablation/refinement audit logs
|/  |   
|    .gitignore                      |   9 +-
|    CHANGELOG.md                    |  17 +++
|    docs/EXPERIMENT_LOG.md          |  23 +++
|    logs/ablation_v3_1_worker01.csv | 297 ++++++++++++++++++++++++++++++++++++
|    4 files changed, 344 insertions(+), 2 deletions(-)

* 5ea95d7 2026-12-05 lx (tag: v3.1-baseline) — v3.1: external LDL backsolve module with deterministic parallel mode  
   .gitignore                    |   12 +
   ACCEPTANCE_REPORT.md          |  163 +++
   acceptance_table_30.csv       |   86 ++
   benchmark_runner.cpp          |  420 ++++++
   build.sh                      |   14 +
   check_accuracy.cpp            |  179 +++
   check_threads.cpp             |   70 +
   harness.cpp                   |  489 +++++++
   mtx_reader.hpp                |  191 +++
   profile_tool.cpp              |  171 +++
   results_30_worker01.csv       |   86 ++
   results_multirhs_worker01.csv |   31 +
   run_all_benchmarks.py         |   33 +
   run_all_v3.py                 |   49 +
   src/exports.map               |    6 +
   src/ncs_ext_backsolve.cpp     | 2858 +++++++++++++++++++++++++++++++++++++++
   test_deterministic.cpp        |  252 ++++
   test_ext_module.cpp           |  196 +++
   18 files changed, 5306 insertions(+)
```
