# Release Manifest — v6.0

> Auto-generated for offline ZIP delivery (no `.git` directory required).

## 1. Version Identity
- **Version**: `v6.0`
- **Commit**: `19e029a9e8f886a54922c3023cf7756596494693` (`19e029a`)
- **Branch**: `main`
- **Previous Baseline**: `v5.2`
- **Generated At**: 2026-12-10 10:47:35 UTC

## 2. Core Delivery Checksums (`sha256sum -c releases/v6.0/SHA256SUMS`)
```text
a621605fb435e44c29ba9263b74c30a30965b5f03facf71a67b229a76dad0a4f  src/platform_arch.hpp
08e8fad9bd619f4f61da3deef16aef750660624f04418645cf576853f24be7fb  src/simd_kernels.hpp
64e18c6f141ab94aea416f9c1da372244db09484fd4b2c1ecca9fd6933386c1b  src/solve_plan.hpp
dbee4993d2d593b64baddb185273e2af3987f9b9c849805098bf11287d6fed45  src/iter_refine.hpp
0e0fb271ff13b3b9e9e2d64d19b7a7689773e18152da59b24c2746cb655e8db7  include/NcsLdlExtRefine.h
5c7d692330ec76c2def11499147191f76f5051e675ba99ac0c72d436217efb0f  src/ncs_ext_backsolve.cpp
7aa84b0050894e28c834da40bf2916b7eb1f9e3e0d5ceba752abd9188564b350  src/exports.map
572a65b7f0e8179dc9129b0c98f182d9bd8fb4d2686cf2d635c17cc3cda7e047  build.sh
```

## 3. Changed Files Summary (`v5.2..v6.0`)
```text
 bench/benchmark_v6_ir.cpp |  298 +++++++
 bench/ir_shim.cpp         |   19 +
 src/iter_refine.hpp       | 1115 +++++++++++++++++++++++-
 src/ncs_ext_backsolve.cpp |   66 +-
 src/platform_arch.hpp     |  218 ++++-
 src/solve_plan.hpp        | 2083 +++++++++++++++++++++++++++++++++------------
 6 files changed, 3255 insertions(+), 544 deletions(-)
```

## 4. Commit History (`v5.2..v6.0`)
```text
19e029a 2026-12-10 lx — Merge branch 'feat/v6.0-dataflow-overlap' into main (v6.0)
b60a6ff 2026-12-10 lx — feat(v6.0): single-RHS dataflow DAG, Roofline L3 HybridGate, zero-atomic SpMV & subtree-pipelined Solve+IR
 CHANGELOG.md                    |   46 +
 README.md                       |  100 +-
 bench/benchmark_v6_ir.cpp       |  298 ++++++
 bench/ir_shim.cpp               |   19 +
 docs/EXPERIMENT_LOG.md          |   35 +
 logs/v6.0/core19_t16_v52.csv    |   20 +
 logs/v6.0/core19_t16_v60_o2.csv |   20 +
 logs/v6.0/core19_t16_v60_o3.csv |   20 +
 logs/v6.0/ir10_ab.csv           |   51 +
 logs/v6.0/isa4_avx2_t16_v52.csv |    5 +
 logs/v6.0/isa4_avx2_t16_v60.csv |    5 +
 logs/v6.0/mrhs6_t16_n4_v52.csv  |    7 +
 logs/v6.0/mrhs6_t16_n4_v60.csv  |    7 +
 logs/v6.0/scale9_t16_d1_v52.csv |   10 +
 logs/v6.0/scale9_t16_d1_v60.csv |   10 +
 logs/v6.0/scale9_t32_d0_v52.csv |   10 +
 logs/v6.0/scale9_t32_d0_v60.csv |   10 +
 logs/v6.0/scale9_t32_d1_v52.csv |   10 +
 logs/v6.0/scale9_t32_d1_v60.csv |   10 +
 logs/v6.0/scale9_t8_d0_v52.csv  |   10 +
 logs/v6.0/scale9_t8_d0_v60.csv  |   10 +
 releases/v6.0/REPORT.md         |  129 +++
 scripts/make_release_bundle.sh  |    2 +
 src/iter_refine.hpp             | 1115 ++++++++++++++++++++-
 src/ncs_ext_backsolve.cpp       |   66 +-
 src/platform_arch.hpp           |  218 +++-
 src/solve_plan.hpp              | 2083 +++++++++++++++++++++++++++++----------
 tests/test_v6_unit_ir.cpp       |  505 ++++++++++
 28 files changed, 4245 insertions(+), 586 deletions(-)
```

## 5. Offline Patch
- Unified core diff saved at: `releases/v6.0/diff_from_v5.2.patch`
