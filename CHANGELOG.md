# Changelog — NCS External LDL BackSolve & Iterative Refinement Module

## [v4.0] - 2026-12-07 (Merged from `feat/v4-portable-refine`)
### Added
- **Cross-Architecture Portable Build & Runtime Multi-ISA Dispatch (`src/simd_kernels.hpp`, `build.sh`)**:
  - Replaced hardcoded `-march=znver4 -mtune=znver4` with target-aware baseline flags (`-march=x86-64 -mtune=generic` on `x86_64`, `-march=armv8-a` on `aarch64`, portable C++20 fallback elsewhere).
  - Implemented 5 register-blocked micro-kernel backends behind a unified `SimdKernels` dispatch table:
    - `x86-avx512f` (`64x4` single-RHS / `8x8` masked multi-RHS, `#pragma GCC target("avx512f,fma")`)
    - `x86-avx2-fma` (`32x4` single-RHS / `8x4` multi-RHS, `#pragma GCC target("avx2,fma")`)
    - `arm64-sve` (predicated vector-length-agnostic `svfloat64_t` kernels via `AT_HWCAP & HWCAP_SVE` when `svcntd() >= 4`)
    - `arm64-neon` (`16x4` single-RHS / `8x2` multi-RHS using 32x128-bit ASIMD registers, mandatory ARMv8-A baseline)
    - `scalar-blocked` (`32x4` / `4-col` register-blocked portable C++20 fallback)
  - Added `NCS_EXTERNAL_LDL_ISA=auto|avx512|avx2|sve|neon|scalar` runtime override for testing and diagnostics.
- **NUMA + L3 Cache Domain Adaptive Topology (`src/platform_arch.hpp`)**:
  - Generalized `CpuTopology` to discover `(numaNode, l3CacheId)` composite domains plus L2/L3 cache capacities (`adaptiveTopBufCap`), compatible with both AMD EPYC multi-CCD and ARM Kunpeng multi-die / multi-NUMA servers.
  - Added `NCS_EXTERNAL_LDL_AFFINITY=auto|on|off` (`Auto` spreads threads across domains on multi-NUMA or partial-chip `T <= physCores/2`, while leaving single-NUMA high-thread runs unconstrained and restoring `baseAllowedMask`).
  - Portable spin-wait (`_mm_pause()` on x86, `yield` on ARM64) and `__builtin_prefetch`.
- **High-Performance Iterative Refinement Engine & Dual-Channel C ABI (`include/NcsLdlExtRefine.h`, `src/iter_refine.hpp`)**:
  - **Channel 1**: Context extension `NcsLdlRefineContextExt` packed into `NcsLdlBackSolveContext::reserved` (`NCS_LDL_REFINE_EXT_MAGIC = 0x4E435246u`) via `ncs_ldl_external_backsolve`.
  - **Channel 2**: Standalone exported symbol `ncs_ldl_external_solve_refine` supporting both in-place (`sol == rhs`) and out-of-place (`sol != rhs`) execution, as well as 32-bit (`int32_t`) and 64-bit (`int64_t`) upper-CSR row pointers.
  - **Single-Pass Fused Parallel Symmetric Upper-CSR `Residual + |A||x| + Berr`**: Eliminates legacy two-pass matrix traversal; partitions rows by `nnz` weight (`MatrixMeta` LRU cache); uses thread-owned partition slices (`98%+` lock-free) + lightweight cross-partition halo (atomic in non-deterministic mode, strip-mined fixed-order window in deterministic mode with `memcmp == 0`).
  - **Active-RHS Compaction & Fused SIMD `BackupAndAxpy`**: Solves only unconverged columns `nAct <= nRhs` and fuses solution backup + correction update into a single vectorized pass.

### Fixed (vs. Legacy `/home/lx/refine.txt`)
- Fixed unchecked final refinement step (`step == maxIterRefineSteps` now verifies post-update errors and rolls back bit-for-bit on degradation).
- Default `NCS_LDL_REFINE_STRATEGY_IMPROVED` replaces unscaled 2-norm residual (`||b-Ax||_2 / ||b||_2`) and `1e-20` threshold with normwise scaled backward error $\eta_\infty = \|b-Ax\|_\infty / (\|A\|_\infty \|x\|_\infty + \|b\|_\infty)$, `5 * DBL_EPSILON` machine-precision floor, Arioli-Demmel-Duff stagnation early-stop ($\rho = 0.5$), and singular nullspace blow-up rollback guard; retains `NCS_LDL_REFINE_STRATEGY_LEGACY` compatibility mode.

### Verified (`worker01`, Slurm Job `1971`)
- `test_v4_portable_refine`: **21/21 PASS** across `avx512`, `avx2`, `scalar` (including `memcmp == 0` bit-exact deterministic parallel refinement).
- Multi-ISA pure BackSolve geomean speedup vs. native:
  - `nRhs = 1` (30 cases): `AVX-512` **3.87x** (`4.28x` at 32t), `AVX2+FMA` **4.07x** (`4.42x` at 32t), `Scalar` **3.50x** (`4.00x` at 32t).
  - `nRhs = 17` (24 cases): `AVX-512` **3.26x** (`3.85x` at 32t), `AVX2+FMA` **2.56x** (`3.29x` at 32t), `Scalar` **2.17x** (`2.88x` at 32t).
- Full Solve + Iterative Refinement geomean speedup vs. native `IterRefine`:
  - `nRhs = 1` (12 matrices x 3 thread counts): `Ext-Improved` **2.95x (8t) / 3.68x (16t) / 3.90x (32t)** (up to **10.50x** on `ecology1`, **8.00x** on `Spielman_k300`, **4.02x** on `Long_Coup_dt6`); `Ext-Legacy` (same threshold) **2.76x / 3.47x / 3.54x**.
  - `cond-mat-2005` (`2,394` perturbed pivots): `Ext-Improved` recovers $\eta_\infty$ from `1.32e-03` (native false rollback) down to **`1.64e-18`** while running **3.62x~3.94x** faster.

## [v3.1-baseline] - 2026-12-05 (Commit `5ea95d7`)
- Added deterministic parallel mode (`Send-Buffer Pull` in forward solve) controlled via `ctx->reserved[0]` or `NCS_EXTERNAL_LDL_DETERMINISTIC=1` (`memcmp == 0` verified across `nRhs = 1, 3, 17, 35` and `8/16/32` threads).
- Full 30-matrix `LDL30.csv` benchmark on exclusive `worker01` (Job `1762`): 100% pass rate (85/85), geometric mean speedups **4.08x (8t) / 4.30x (16t) / 4.49x (32t)** (**4.29x** overall).
