## [v5.0] - 2026-12-08

### 鍙樻洿鏂囦欢娓呭崟锛堢浉瀵?v4.0锛?- `src/platform_arch.hpp`锛欳++17 鏃犻攣 `uint64_t` CAS 鏇夸唬 C++20 `std::atomic_ref`锛涘 NUMA 鏈湴鍖?`AffinityPolicy::Auto` 涓?`AffinityPolicy::Local`锛沗SpinBarrier` 鍏变韩璐熻浇璁╁嚭璋冧紭銆?- `src/simd_kernels.hpp`锛氬叏闈㈠崌绾?ARM64 `k_sve` 澶氬彸绔」锛?-row 脳 VL GEMM銆?-col GEMM^T銆?-col TRSM銆佹樉寮?SVE `diagInv`/`2x2`锛夊強 `k_sve`/`k_avx512`/`k_avx2` 256 琛?L1 椹荤暀 `tmp256` 4-col 澶栧惊鐜紙娑堥櫎瀹界瀵嗛潰鏉?L1 dTLB 鎶栧姩锛変笌 `kBlock=512` L1 鍒嗗潡锛沗k_avx512` 4-col TRSM 涓庢樉寮?AVX-512 `diagInv`/`2x2`銆?- `src/solve_plan.hpp`锛氬皢 `FactorPlan` 鎷嗗垎涓?`SymbolicPlan`锛堢函绗﹀彿鎸囩汗锛岄噸鍒嗚В 100% 鍛戒腑澶嶇敤锛変笌杞婚噺 `NumericAux`锛堜粎閲嶅缓 `swapOff`/`p2x2Off`锛屾秷闄?`permScale` 鎷疯礉锛夛紱澶ц妯?`inGatherIdx` 骞惰鏋勫缓锛涗慨澶?`bigNodes` 琛屽潡涓婂彇鏁寸┖杞?bug锛坄SplitBlockRange`锛夛紱鍚屽眰澶?`bigNodes` 鍓嶄唬骞惰 `L22` TRSV 涓庡洖浠ｅ垎缁勫苟琛岋紙鎬诲睆闅滄暟鐢?`2B` 闄嶈嚦 `2`锛夈€?- `src/ncs_ext_backsolve.cpp` & `src/exports.map`锛氱Щ闄ゅ `NcsLdlBackSolveContext::reserved[]` 鐨勫叏閮ㄨ鍐欙紙鍏煎 NCSolver 3.7.3 `hasMatrix` ABI锛夛紱绮剧畝瀵煎嚭琛ㄣ€?- `build.sh`锛氫弗鏍奸噰鐢?`-std=c++17 -Wall -Wextra -Werror` 鏋勫缓锛堟敮鎸?`OPT_LEVEL=O2|O3`銆乣NCS_ROOT` 鐜鍙橀噺锛岄浂纭紪鐮佽矾寰勶級銆?- `benchmark_v5_dual.cpp` & `run_v5_bench.py`锛氭柊澧炴棤纭紪鐮佽矾寰勭殑 CLI 鍙屽彛寰勶紙绋虫€?+ 閲嶅垎瑙ｉ娆℃眰瑙ｏ級娴嬭瘯濂椾欢锛屽吋瀹规爣鍑?`"name path"` 鐭╅樀娓呭崟鏍煎紡銆?- `mtx_reader.hpp`锛氫慨澶?`int r = 0, c = 0;` 鏈垵濮嬪寲鍛婅浠ラ€氳繃 `-Wall -Wextra -Werror`銆?
### 缂栬瘧鍛戒护锛圕++17 闆跺憡璀﹀熀绾匡級
```bash
# 鏍稿績 .so锛?O2 鍐呴儴闆嗘垚鍩虹嚎 / -O3 鐢熶骇鏋勫缓鍧囬浂鍛婅閫氳繃锛?NCS_ROOT=/path/to/NCSolver OPT_LEVEL=O2 ./build.sh
NCS_ROOT=/path/to/NCSolver OPT_LEVEL=O3 ./build.sh

# 鍙屽彛寰勫熀鍑嗘祴璇曠▼搴?g++ -std=c++17 -O3 -Wall -Wextra -Werror -pthread -fopenmp \
    -I/path/to/openmpi/include -I"${NCS_ROOT}/include" -I. benchmark_v5_dual.cpp \
    -L"${NCS_ROOT}/lib" -L/path/to/openmpi/lib \
    -Wl,-rpath,"${NCS_ROOT}/lib":/path/to/openmpi/lib \
    -lNCSolver -lmpi -ldl -lz -o benchmark_v5_dual
```

### 鍏抽敭鎬ц兘楠岃瘉缁撴灉锛坢aster: AMD EPYC 9T24 32C/64T, GCC, -std=c++17 -O3, 杞昏浇鍏变韩鐜锛?- **16t, nRhs=1锛?4 鐭╅樀鍚?Cube_Coup_dt0锛?*锛氱ǔ鎬佸嚑浣曞钩鍧?**3.76x**锛?3 鐭╅樀 **3.89x**锛夛紝閲嶅垎瑙ｅ悗棣栨姹傝В鍑犱綍骞冲潎 **3.65x**锛?3 鐭╅樀 **3.76x**锛夛紝**閲嶅垎瑙ｉ娆℃眰瑙ｆ€ц兘淇濇寔鐜?96.7%**锛堣緝 v4.0 鍐呴儴娴嬭瘯鐨?81.8% 澶у箙鎻愬崌锛夈€?- **绾跨▼鎵╁睍鎬э紙6 鐭╅樀, nRhs=1锛?*锛?t 绋虫€?**3.65x** / 閲嶅垎瑙ｉ娆?**3.52x**锛?2t 绋虫€?**3.17x** / 閲嶅垎瑙ｉ娆?**3.22x**銆?- **澶氬彸绔」锛?6t, 6 鐭╅樀锛?*锛歚nRhs=4` 绋虫€?**5.51x** / 閲嶅垎瑙ｉ娆?**5.45x**锛沗nRhs=17` 绋虫€?**4.93x** / 閲嶅垎瑙ｉ娆?**4.93x**銆?- **纭畾鎬у苟琛岋紙16t, nRhs=1, det=1, 6 鐭╅樀锛?*锛?/6 浜岃繘鍒堕€愭瘮鐗逛竴鑷达紙`memcmp == 0`锛夛紝绋虫€?**3.44x** / 閲嶅垎瑙ｉ娆?**3.58x**銆?
---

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
