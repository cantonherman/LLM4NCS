# Experiment & Architecture Decision Log

## 1. Baseline Benchmark (`v3.1-baseline`, Slurm Job `1762` on `worker01`, 2026-12-04)
- **Node**: Exclusive `worker01` (AMD EPYC 9T24, 32C/64T, Zen 4 AVX-512, 4x32 MiB L3 CCD, 247 GiB RAM, `Swap=0B`).
- **Results** (`results_30_worker01.csv`, `results_multirhs_worker01.csv`):
  - `nRhs = 1` (85 verified cases across 29 matrices): **4.08x** (8t), **4.30x** (16t), **4.49x** (32t), overall **4.29x** geomean speedup.
  - `nRhs = 3, 17`: **3.24x ~ 4.59x** geomean speedup.
  - Deterministic parallel mode (`Send-Buffer Pull`): `memcmp == 0` across all runs, **1.59x ~ 19.58x** faster than native `deterministicParallel = true`.

## 2. Hardware-Specific vs. Algorithmic Ablation Study (Slurm Job `1768` on `worker01`, 2026-12-05)
- **Raw Data**: `logs/ablation_v3_1_worker01.csv` (296 benchmark rows across 7 matrices x 7 `.so` variants).
- **Key Findings**:
  1. **Algorithmic & Scheduling Dominance (75%~85% of total speedup)**: Pure portable `V6_pure_algo_v3` (`-march=x86-64-v3`, no AVX-512, no CCD affinity, no prefetch) still achieved **3.13x (8t) / 4.11x (16t) / 4.90x (32t)** over native (`nRhs=1`) and **2.00x / 2.93x / 3.61x** (`nRhs=17`).
  2. **SIMD Register-Blocked Micro-Kernels (+19% at 32t to +47% at 1t/8t)**: Hand-unrolled 4-column TRSV and register-blocked `L21` / `L21^T` give major gains on medium/dense panels (`mouse_gene`, `Ga19As19H42`, `CurlCurl_2`) when memory channels are not yet saturated. Motivated building dedicated 4-col/register-blocked `AVX2+FMA` and `ARM64 NEON/SVE` backends alongside `AVX-512`.
  3. **CCD Affinity Nuance**: Useful at `T=8` (+1.5%, spreading 8 threads across all 4 memory controllers) and on multi-NUMA systems, but slightly counterproductive (-2.0% to -4.5%) at `T=16, 32` on a single-NUMA node. Motivated `AffinityPolicy::Auto` (bind across L3/NUMA domains only on multi-NUMA or `T <= physCores/2`, otherwise leave unconstrained and restore base cpuset).
  4. **Software Prefetch & Spin-Wait**: Within +/-1% on dedicated nodes; retained via portable `__builtin_prefetch` and architecture-native spin-pause (`pause` / `yield`) with `sched_yield()` backoff.

## 3. Audit of Legacy Iterative Refinement (`/home/lx/refine.txt`, 2026-12-07)
- **Empirical Findings**:
  1. **Bug — Unchecked Final Refinement Step**: `while (iterRefCnt < maxSteps)` applies `sol += delta` on step `maxSteps - 1` and exits without evaluating `x^{(maxSteps)}` or rolling back if degraded.
  2. **Defect — Unscaled 2-Norm Residual (`||b - Ax||_2 / ||b||_2`) & `1e-20` Threshold**: On `ecology1` (`||A||||x|| >> ||b||`), initial `berr = 7.47e-16` is already machine precision, yet unscaled `resNorm = 403.5` triggers a needless refinement step that degrades residual to `4630.7`. Furthermore, default `iterRefineThreshold = 1e-20 < DBL_EPSILON` forces all `maxSteps` even when `firstRes = 4.09e-17` and `firstBerr = 6.34e-17`.
  3. **Defect — Missing Stagnation & Nullspace Guard**: On singular perturbed systems, stagnant steps run until `maxSteps` and linearly inflate nullspace components (`1e6 -> 6e6`).
  4. **Performance Bottlenecks**: Two separate full-matrix passes over `U` (`ComputeResidualUpperCsr` + `ComputeBerrUpperCsr`), solving all `nRhs` columns instead of `nActiveRhs`, and serial two-pass `std::copy` + `Axpy`.
