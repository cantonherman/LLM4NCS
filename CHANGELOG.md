# Changelog — NCS External LDL BackSolve & Iterative Refinement Module

## [v4.0.0-dev] - 2026-12-07 (Branch: `feat/v4-portable-refine`)
### Planned & In Progress
- **Cross-Architecture Portability (x86_64 & ARM64/aarch64)**:
  - Remove hardcoded `-march=znver4` baseline; compile portable baseline with runtime ISA dispatch (`SimdKernels` vtable).
  - `x86_64` backends: `AVX-512F+FMA` (64x4 / 8x8), `AVX2+FMA` (32x4 / 8x4), and `Portable Scalar` (`NCS_EXTERNAL_LDL_ISA` override supported).
  - `aarch64` backends: `ARMv8 NEON+FMA` (16x4 / 8x2 using 32x128-bit registers) + runtime `SVE` (`AT_HWCAP & HWCAP_SVE`) dispatch.
  - Cache-size & NUMA/L3-domain adaptive topology (`NCS_EXTERNAL_LDL_AFFINITY=auto|on|off`), retaining domain spreading on multi-NUMA / partial-chip runs (`T <= physCores/2`) while avoiding UMA high-thread over-pinning.
- **High-Performance Iterative Refinement (`NcsLdlExtRefine.h`)**:
  - Dual entry points: `NcsLdlBackSolveContext` extension (`NCS_LDL_REFINE_EXT_MAGIC` in `reserved`) + standalone `ncs_ldl_external_solve_refine` (supporting 32-bit and 64-bit upper-CSR).
  - Single-pass fused parallel symmetric Upper-CSR `Residual + |A||x| + Berr` kernel, active-RHS column compaction, and fused parallel SIMD `Backup + Axpy`.
  - Improved strategy (`NCS_LDL_REFINE_STRATEGY_IMPROVED`, default) fixing final-step unverified rollback bug, unscaled residual false-nonconvergence (`eta = ||r||_inf / (||A||_inf ||x||_inf + ||b||_inf)`), Arioli-Demmel-Duff stagnation early-stop, and nullspace blow-up guard; retains `NCS_LDL_REFINE_STRATEGY_LEGACY` switch for direct comparison.

## [v3.1-baseline] - 2026-12-05 (Commit `5ea95d7`)
- Added deterministic parallel mode (`Send-Buffer Pull` in forward solve) controlled via `ctx->reserved[0]` or `NCS_EXTERNAL_LDL_DETERMINISTIC=1` (`memcmp == 0` verified across `nRhs = 1, 3, 17, 35` and `8/16/32` threads).
- Full 30-matrix `LDL30.csv` benchmark on exclusive `worker01` (Job `1762`): 100% pass rate (85/85), geometric mean speedups **4.08x (8t) / 4.30x (16t) / 4.49x (32t)** (**4.29x** overall).
