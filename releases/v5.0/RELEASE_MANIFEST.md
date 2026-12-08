# Release Manifest — v5.0

> Auto-generated for offline ZIP delivery (no `.git` directory required).

## 1. Version Identity
- **Version**: `v5.0`
- **Commit**: `b8991198160e25abd5b0b61f4af963121ac70beb` (`b899119`)
- **Branch**: `main`
- **Previous Baseline**: `v4.0`
- **Generated At**: 2026-12-08 11:03:59 UTC

## 2. Core Delivery Checksums (`sha256sum -c releases/v5.0/SHA256SUMS`)
```text
656bc0b9dcb650584d3f4693e27ae0db49a36da620a618937743777dcafdd463  src/platform_arch.hpp
270b2e92fc0fb249f68156f022b114d95d73d1374d059dfe3215aae31ffffdf7  src/simd_kernels.hpp
6358b8df6442cfcf5c0258d0b41bd44b2306c43ebad83e48870f61cac56ec7b0  src/solve_plan.hpp
1c8eac4f867c9caa21a671448551c24be8e0988750c67ba371d0984cc7d79ff9  src/ncs_ext_backsolve.cpp
7aa84b0050894e28c834da40bf2916b7eb1f9e3e0d5ceba752abd9188564b350  src/exports.map
572a65b7f0e8179dc9129b0c98f182d9bd8fb4d2686cf2d635c17cc3cda7e047  build.sh
```

## 3. Changed Files Summary (`v4.0..v5.0`)
```text
 bench/benchmark_v5_dual.cpp | 359 +++++++++++++++++++
 bench/mtx_reader.hpp        | 191 ++++++++++
 bench/run_v5_bench.py       | 107 ++++++
 build.sh                    |  15 +-
 src/exports.map             |   1 -
 src/ncs_ext_backsolve.cpp   |  66 +---
 src/platform_arch.hpp       | 292 ++++++++++++----
 src/simd_kernels.hpp        | 826 ++++++++++++++++++++++++++++++++++++++-----
 src/solve_plan.hpp          | 832 ++++++++++++++++++++++++++++++--------------
 9 files changed, 2208 insertions(+), 481 deletions(-)
```

## 4. Commit History (`v4.0..v5.0`)
```text
b899119 2026-12-08 lx — docs(releases): add unified offline delivery bundles under releases/ with manifest and diff patch
 README.md                                          |   60 +-
 .../v3.1/REPORT.md                                 |    0
 releases/v4.0/REPORT.md                            |  118 +
 releases/v5.0/RELEASE_MANIFEST.md                  |   96 +
 releases/v5.0/REPORT.md                            |   95 +
 releases/v5.0/diff_from_v4.0.patch                 | 2926 ++++++++++++++++++++
 scripts/make_release_bundle.sh                     |   76 +
 7 files changed, 3347 insertions(+), 24 deletions(-)

2c99c2c 2026-12-08 lx — chore: reorganize repository layout, add README and fix v5.0 changelog/log formatting
 .gitignore                                         | 13 +++-
 CHANGELOG.md                                       | 58 +++++++++------
 README.md                                          | 85 ++++++++++++++++++++++
 .../benchmark_runner.cpp                           |  0
 .../benchmark_v4_suite.cpp                         |  0
 check_accuracy.cpp => archive/check_accuracy.cpp   |  0
 check_threads.cpp => archive/check_threads.cpp     |  0
 harness.cpp => archive/harness.cpp                 |  0
 profile_tool.cpp => archive/profile_tool.cpp       |  0
 .../run_all_benchmarks.py                          |  0
 run_all_v3.py => archive/run_all_v3.py             |  0
 run_v4_bench.py => archive/run_v4_bench.py         |  0
 .../test_deterministic.cpp                         |  0
 test_ext_module.cpp => archive/test_ext_module.cpp |  0
 .../test_v4_portable_refine.cpp                    |  0
 .../benchmark_v5_dual.cpp                          |  0
 mtx_reader.hpp => bench/mtx_reader.hpp             |  0
 run_v5_bench.py => bench/run_v5_bench.py           |  0
 .../ACCEPTANCE_REPORT_v3.1.md                      |  0
 docs/EXPERIMENT_LOG.md                             | 68 ++++++++---------
 logs/{ => v3.1}/ablation_v3_1_worker01.csv         |  0
 .../v3.1/acceptance_table_30.csv                   |  0
 .../v3.1/results_30_worker01.csv                   |  0
 .../v3.1/results_multirhs_worker01.csv             |  0
 logs/{ => v4.0}/v4_isa_nrhs17_worker01.csv         |  0
 logs/{ => v4.0}/v4_isa_nrhs1_worker01.csv          |  0
 logs/{ => v4.0}/v4_refine_nrhs1_worker01.csv       |  0
 logs/{ => v4.0}/v4_refine_nrhs3_worker01.csv       |  0
 logs/v5.0/v5_core13_16t_r1.csv                     | 14 ----
 logs/v5.0/v5_core16_16t_r1.csv                     |  2 -
 30 files changed, 164 insertions(+), 76 deletions(-)

a12db54 2026-12-08 lx — Merge feat/v5-dense-numa-symcache: release v5.0
c1d8208 2026-12-08 lx — feat(v5.0): C++17 strictness, NUMA-local affinity, SVE/dense/multi-RHS kernels, symbolic cache split & bigNodes parallelism
 CHANGELOG.md                    |  18 +
 benchmark_v5_dual.cpp           | 359 +++++++++++++++++
 build.sh                        |  15 +-
 docs/EXPERIMENT_LOG.md          |  16 +
 logs/v5.0/v5_core13_16t_r1.csv  |  14 +
 logs/v5.0/v5_core14_16t_r1.csv  |  15 +
 logs/v5.0/v5_core16_16t_r1.csv  |   2 +
 logs/v5.0/v5_fast6_16t_det1.csv |   7 +
 logs/v5.0/v5_fast6_16t_r17.csv  |   7 +
 logs/v5.0/v5_fast6_16t_r4.csv   |   7 +
 logs/v5.0/v5_fast6_32t_r1.csv   |   7 +
 logs/v5.0/v5_fast6_8t_r1.csv    |   7 +
 mtx_reader.hpp                  |   2 +-
 run_v5_bench.py                 | 107 ++++++
 src/exports.map                 |   1 -
 src/ncs_ext_backsolve.cpp       |  66 +---
 src/platform_arch.hpp           | 292 +++++++++++---
 src/simd_kernels.hpp            | 826 +++++++++++++++++++++++++++++++++++----
 src/solve_plan.hpp              | 832 +++++++++++++++++++++++++++-------------
 19 files changed, 2118 insertions(+), 482 deletions(-)
```

## 5. Offline Patch
- Unified core diff saved at: `releases/v5.0/diff_from_v4.0.patch`
