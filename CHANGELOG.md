# Changelog — NCS External LDL BackSolve & Iterative Refinement Module

## [v5.0] - 2026-12-08 (Merged from `feat/v5-dense-numa-symcache`)

### Changed Files (vs. `v4.0`)
- `src/platform_arch.hpp`: Replaced C++20 `std::atomic_ref<double>` with C++17 lock-free `uint64_t` CAS; upgraded `AffinityPolicy::Auto` to NUMA-local placement on multi-NUMA hosts (plus explicit `AffinityPolicy::Local`); tuned `SpinBarrier` yield backoff to `2048` for shared-load resilience.
- `src/simd_kernels.hpp`: Upgraded ARM64 `k_sve` multi-RHS micro-kernels (`8-row x VL` GEMM, `4-col x VL` GEMM^T, `4-col` TRSM, explicit SVE `diagInv`/`2x2` scaling); added L1-resident 256-row `tmp256` + 4-column outer sweep to `k_sve`, `k_avx512`, and `k_avx2` `L21GemvScatter1` (eliminating L1 dTLB thrashing on wide dense panels) and `kBlock=512` L1 tiling; upgraded `k_avx512` `ForwardDiagMulti`/`BackwardDiagMulti` to 4-column TRSM + explicit SIMD `diagInv`/`2x2`.
- `src/solve_plan.hpp`: Split `FactorPlan` into `SymbolicPlan` (100% reused across repeated `Factorize()` calls via pure symbolic fingerprint) and lightweight `NumericAux` (O(`nSup + num2x2`) `swapOff`/`p2x2Off` rebuild, removed `permScale` allocation/copy); parallelized `inGatherIdx` build for `n >= 262144`; fixed `bigNodes` ceiling idle-thread bug via `SplitBlockRange`; parallelized multi-`bigNode` top levels (parallel forward `L22` TRSV + deterministic team-parallel backward `L21^T`/`w`-reduction/`L22^T` TRSV, reducing barriers from `2B` to `2`).
- `src/ncs_ext_backsolve.cpp` & `src/exports.map`: Removed all reads/writes of `NcsLdlBackSolveContext::reserved[]` for NCSolver 3.7.3+ `hasMatrix` ABI compatibility; streamlined export map to `ncs_ldl_external_backsolve`.
- `build.sh`: Enforced strict `-std=c++17 -Wall -Wextra -Werror` with configurable `OPT_LEVEL=O2|O3` and `NCS_ROOT` (zero hardcoded paths).
- `bench/benchmark_v5_dual.cpp`, `bench/run_v5_bench.py`, `bench/mtx_reader.hpp`: Added portable CLI dual-metric benchmark (steady-state + first-solve after re-Factorize) supporting standard `"name path"` matrix lists; fixed uninitialized `r, c` warning in `mtx_reader.hpp`.

### Build Commands (C++17 Zero-Warning Baseline)
```bash
NCS_ROOT=/path/to/NCSolver OPT_LEVEL=O2 ./build.sh
NCS_ROOT=/path/to/NCSolver OPT_LEVEL=O3 ./build.sh

g++ -std=c++17 -O3 -Wall -Wextra -Werror -pthread -fopenmp \
    -I/path/to/openmpi/include -I"${NCS_ROOT}/include" -Ibench \
    bench/benchmark_v5_dual.cpp \
    -L"${NCS_ROOT}/lib" -L/path/to/openmpi/lib \
    -Wl,-rpath,"${NCS_ROOT}/lib":/path/to/openmpi/lib \
    -lNCSolver -lmpi -ldl -lz -o bench/benchmark_v5_dual
```

### Verified (`master`: AMD EPYC 9T24 32C/64T, GCC, `-std=c++17 -O3`, light shared load `~2.2`)
- **16t, `nRhs = 1` (14 matrices incl. `Cube_Coup_dt0`)**: steady geomean **3.76x** (13 matrices **3.89x**); first-solve after re-Factorize **3.65x** (13 matrices **3.76x**) — **97.1% retention** (up from 81.8% in internal `v4.0` test).
- **Thread scaling (6 matrices, `nRhs = 1`)**: 8t steady **3.65x** / refac1 **3.52x**; 32t steady **3.17x** / refac1 **3.22x**.
- **Multi-RHS (16t, 6 matrices)**: `nRhs = 4` steady **5.51x** / refac1 **5.45x**; `nRhs = 17` steady **4.93x** / refac1 **4.93x**.
- **Deterministic parallel (`16t, nRhs = 1, det = 1`, 6 matrices)**: **6/6** bit-exact (`memcmp == 0`), steady **3.44x** / refac1 **3.58x**.
- Raw logs: `logs/v5.0/*.csv`.

---

## [v4.0] - 2026-12-07 (Merged from `feat/v4-portable-refine`)
### Added
- **Cross-Architecture Portable Build & Runtime Multi-ISA Dispatch (`src/simd_kernels.hpp`, `build.sh`)**:
  - Replaced hardcoded `-march=znver4 -mtune=znver4` with target-aware baseline flags (`-march=x86-64 -mtune=generic` on `x86_64`, `-march=armv8-a` on `aarch64`, portable fallback elsewhere).
  - Implemented 5 register-blocked micro-kernel backends behind a unified `SimdKernels` dispatch table:
    - `x86-avx512f` (`64x4` single-RHS / `8x8` masked multi-RHS, `#pragma GCC target("avx512f,fma")`)
    - `x86-avx2-fma` (`32x4` single-RHS / `8x4` multi-RHS, `#pragma GCC target("avx2,fma")`)
    - `arm64-sve` (predicated vector-length-agnostic `svfloat64_t` kernels via `AT_HWCAP & HWCAP_SVE` when `svcntd() >= 4`)
    - `arm64-neon` (`16x4` single-RHS / `8x2` multi-RHS using 32x128-bit ASIMD registers, mandatory ARMv8-A baseline)
    - `scalar-blocked` (`32x4` / `4-col` register-blocked portable fallback)
  - Added `NCS_EXTERNAL_LDL_ISA=auto|avx512|avx2|sve|neon|scalar` runtime override for testing and diagnostics.
- **NUMA + L3 Cache Domain Adaptive Topology (`src/platform_arch.hpp`)**:
  - Generalized `CpuTopology` to discover `(numaNode, l3CacheId)` composite domains plus L2/L3 cache capacities (`adaptiveTopBufCap`), compatible with both AMD EPYC multi-CCD and ARM Kunpeng multi-die / multi-NUMA servers.
  - Added `NCS_EXTERNAL_LDL_AFFINITY=auto|on|off`.
  - Portable spin-wait (`_mm_pause()` on x86, `yield` on ARM64) and `__builtin_prefetch`.
- **High-Performance Iterative Refinement Engine & Dual-Channel C ABI (`include/NcsLdlExtRefine.h`, `src/iter_refine.hpp`)**:
  - Single-pass fused parallel symmetric upper-CSR `Residual + |A||x| + Berr`, active-RHS compaction, and fused SIMD `BackupAndAxpy`.

### Fixed (vs. Legacy `/home/lx/refine.txt`)
- Fixed unchecked final refinement step (`step == maxIterRefineSteps` now verifies post-update errors and rolls back bit-for-bit on degradation).
- Default `NCS_LDL_REFINE_STRATEGY_IMPROVED` replaces unscaled 2-norm residual (`||b-Ax||_2 / ||b||_2`) and `1e-20` threshold with normwise scaled backward error $\eta_\infty = \|b-Ax\|_\infty / (\|A\|_\infty \|x\|_\infty + \|b\|_\infty)$, `5 * DBL_EPSILON` floor, Arioli-Demmel-Duff stagnation early-stop ($\rho = 0.5$), and singular nullspace blow-up rollback guard.

### Verified (`worker01`, Slurm Job `1971`)
- `test_v4_portable_refine`: **21/21 PASS** across `avx512`, `avx2`, `scalar` (including `memcmp == 0` bit-exact deterministic parallel refinement).
- Multi-ISA pure BackSolve geomean speedup vs. native:
  - `nRhs = 1` (30 cases): `AVX-512` **3.87x** (`4.28x` at 32t), `AVX2+FMA` **4.07x** (`4.42x` at 32t), `Scalar` **3.50x** (`4.00x` at 32t).
  - `nRhs = 17` (24 cases): `AVX-512` **3.26x** (`3.85x` at 32t), `AVX2+FMA` **2.56x** (`3.29x` at 32t), `Scalar` **2.17x** (`2.88x` at 32t).
- Full Solve + Iterative Refinement geomean speedup vs. native `IterRefine`:
  - `nRhs = 1` (12 matrices x 3 thread counts): `Ext-Improved` **2.95x (8t) / 3.68x (16t) / 3.90x (32t)**; `Ext-Legacy` **2.76x / 3.47x / 3.54x**.
  - Raw logs: `logs/v4.0/*.csv`.

---

## [v3.1-baseline] - 2026-12-05 (Commit `5ea95d7`)
- Added deterministic parallel mode (`Send-Buffer Pull` in forward solve) (`memcmp == 0` verified across `nRhs = 1, 3, 17, 35` and `8/16/32` threads).
- Full 30-matrix benchmark on exclusive `worker01` (Job `1762`): 100% pass rate (85/85), geometric mean speedups **4.08x (8t) / 4.30x (16t) / 4.49x (32t)** (**4.29x** overall).
- Raw logs: `logs/v3.1/*.csv`.
