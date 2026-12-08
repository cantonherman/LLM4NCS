# Release Manifest — v3.1

> Auto-generated for offline ZIP delivery (no `.git` directory required).

## 1. Version Identity
- **Version**: `v3.1`
- **Commit**: `5ea95d7b227bcc6333e0fb001b5da536b118e5a4` (`5ea95d7`)
- **Branch**: `main`
- **Previous Baseline**: `N/A`
- **Generated At**: 2026-12-08 11:03:59 UTC

## 3. Commit Snapshot
```text
5ea95d7 2026-12-05 lx — v3.1: external LDL backsolve module with deterministic parallel mode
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
 src/ncs_ext_backsolve.cpp     | 2858 +++++++++++++++++++++++++++++++++++++++++
 test_deterministic.cpp        |  252 ++++
 test_ext_module.cpp           |  196 +++
 18 files changed, 5306 insertions(+)
```
