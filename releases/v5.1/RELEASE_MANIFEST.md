# Release Manifest — v5.1

> Auto-generated for offline ZIP delivery (no `.git` directory required).

## 1. Version Identity
- **Version**: `v5.1`
- **Commit**: `a300493e3e83d33ed991bcb3fe57f3c85c5b9d2a` (`a300493`)
- **Branch**: `main`
- **Previous Baseline**: `v5.0`
- **Generated At**: 2026-12-09 05:27:52 UTC

## 2. Core Delivery Checksums (`sha256sum -c releases/v5.1/SHA256SUMS`)
```text
05e70957af817348030876a5e5eeaa0fadad7e00cccfe4db593cb44366f18ee7  src/platform_arch.hpp
cc75f9229eab83aa0ce6bdd0aab754185ce8ba61350f81ad38ea94e68c61f6b0  src/simd_kernels.hpp
e32e502da803d69d392551cb0ca51062c33b5a6b7d582cd0b0442719854923a4  src/solve_plan.hpp
4f705dbbc339417082a84723aaf89520e1bcd9cf0441a046fdc997657baa46fa  src/ncs_ext_backsolve.cpp
7aa84b0050894e28c834da40bf2916b7eb1f9e3e0d5ceba752abd9188564b350  src/exports.map
572a65b7f0e8179dc9129b0c98f182d9bd8fb4d2686cf2d635c17cc3cda7e047  build.sh
```

## 3. Changed Files Summary (`v5.0..v5.1`)
```text
 bench/benchmark_v5_dual.cpp | 359 +++++++++++++++++++
 bench/mtx_reader.hpp        | 191 ++++++++++
 bench/run_v5_bench.py       | 107 ++++++
 src/ncs_ext_backsolve.cpp   |   4 +-
 src/platform_arch.hpp       |  60 ++--
 src/simd_kernels.hpp        | 836 +++++++++++++++++++++-----------------------
 src/solve_plan.hpp          | 207 ++++++++---
 7 files changed, 1241 insertions(+), 523 deletions(-)
```

## 4. Commit History (`v5.0..v5.1`)
```text
a300493 2026-12-09 lx — docs(v5.1): fix UTF-8 Chinese encoding in CHANGELOG/EXPERIMENT_LOG, update README and add releases/v5.1/REPORT.md
 CHANGELOG.md            | 34 +++++++++++++++++++++++-------
 README.md               | 55 +++++++++++++++++++++++++++----------------------
 docs/EXPERIMENT_LOG.md  | 17 ++++++++++++---
 releases/v5.1/REPORT.md | 51 +++++++++++++++++++++++++++++++++++++++++++++
 4 files changed, 122 insertions(+), 35 deletions(-)

cf3b431 2026-12-09 lx — Merge fix/v5.1-x86-numa-regression: release v5.1
77530a5 2026-12-09 lx — fix(v5.1): eliminate multi-NUMA & single-RHS regressions, zero-memset compliance, 128-row AVX-512, unpredicated SVE, parallel permScale
 CHANGELOG.md                    |   9 +
 SHA256SUMS                      |   3 +
 docs/EXPERIMENT_LOG.md          |   6 +
 logs/v5.1/ab16_16t_r1_v4.csv    |  17 +
 logs/v5.1/ab16_16t_r1_v51.csv   |  17 +
 logs/v5.1/det6_16t_v51.csv      |   7 +
 logs/v5.1/mrhs6_16t_r17_v4.csv  |   7 +
 logs/v5.1/mrhs6_16t_r17_v51.csv |   7 +
 logs/v5.1/mrhs6_16t_r4_v4.csv   |   7 +
 logs/v5.1/mrhs6_16t_r4_v51.csv  |   7 +
 src/ncs_ext_backsolve.cpp       |   4 +-
 src/platform_arch.hpp           |  60 ++-
 src/simd_kernels.hpp            | 836 +++++++++++++++++++---------------------
 src/solve_plan.hpp              | 207 ++++++++--
 14 files changed, 671 insertions(+), 523 deletions(-)

3971020 2026-12-08 lx — chore(releases): complete offline git-replacement metadata (VERSION, GIT_HISTORY.md, SHA256SUMS, per-version manifests & diffs)
 README.md                                   |    7 +-
 VERSION                                     |    1 +
 releases/GIT_HISTORY.md                     |  136 +
 releases/v3.1/RELEASE_MANIFEST.md           |   34 +
 releases/v4.0/RELEASE_MANIFEST.md           |   60 +
 releases/v4.0/diff_from_v3.1-baseline.patch | 9507 +++++++++++++++++++++++++++
 releases/v5.0/RELEASE_MANIFEST.md           |   22 +-
 releases/v5.0/SHA256SUMS                    |    6 +
 scripts/make_release_bundle.sh              |   88 +-
 9 files changed, 9830 insertions(+), 31 deletions(-)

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
```

## 5. Offline Patch
- Unified core diff saved at: `releases/v5.1/diff_from_v5.0.patch`
