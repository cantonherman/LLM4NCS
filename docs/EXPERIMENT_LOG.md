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

## 4. Cross-Architecture Multi-ISA Benchmark (`v4.0`, Slurm Job `1971` on `worker01`, 2026-12-07)
- **Build Configuration**: Portable `-O3 -march=x86-64 -mtune=generic` (`libncs_ext_backsolve.so`), runtime dispatch via `GetSimdKernels()`, `NCS_EXTERNAL_LDL_AFFINITY=auto`.
- **Raw Logs**: `logs/v4_isa_nrhs1_worker01.csv`, `logs/v4_isa_nrhs17_worker01.csv`, `logs/slurm_v4_1971.log`.
- **Geometric Mean Speedups vs. Native `libNCSolver.so` (`maxIterRefineSteps = 0`)**:
  - **`nRhs = 1` (10 matrices: `mario002`, `darcy003`, `cond-mat-2005`, `ca2010`, `ecology1`, `Spielman_k200`, `CurlCurl_2`, `mouse_gene`, `Ga19As19H42`, `CurlCurl_3`)**:
    - `T = 8`: `AVX-512` = **3.34x**, `AVX2+FMA` = **3.54x**, `Scalar-Blocked` = **2.82x**
    - `T = 16`: `AVX-512` = **4.07x**, `AVX2+FMA` = **4.32x**, `Scalar-Blocked` = **3.79x**
    - `T = 32`: `AVX-512` = **4.28x**, `AVX2+FMA` = **4.42x**, `Scalar-Blocked` = **4.00x**
    - Overall (30 cases): `AVX-512` = **3.87x**, `AVX2+FMA` = **4.07x**, `Scalar-Blocked` = **3.50x**
  - **`nRhs = 17` (8 matrices, 24 cases)**:
    - `T = 8`: `AVX-512` = **2.49x**, `AVX2+FMA` = **1.81x**, `Scalar-Blocked` = **1.51x**
    - `T = 16`: `AVX-512` = **3.60x**, `AVX2+FMA` = **2.81x**, `Scalar-Blocked` = **2.33x**
    - `T = 32`: `AVX-512` = **3.85x**, `AVX2+FMA` = **3.29x**, `Scalar-Blocked` = **2.88x**
    - Overall (24 cases): `AVX-512` = **3.26x**, `AVX2+FMA` = **2.56x**, `Scalar-Blocked` = **2.17x**
- **Interpretation**:
  - For `nRhs = 1` (indirect gather/scatter bound), our hand-tuned 32x4 `AVX2+FMA` kernel matches/slightly edges out `AVX-512` on sparse panels (`4.42x` vs `4.28x` at 32t), ensuringolder Intel/AMD x86 CPUs without AVX-512 suffer zero performance loss; similarly on ARM64, the 16x4 `NEON` + predicated `SVE` kernels map directly onto the 32 architectural 128-bit/SVE vector registers.
  - For `nRhs = 17` (dense row-major inner loops), `AVX-512` delivers an additional **+28%** geomean speedup over `AVX2` (`3.26x` vs `2.56x`), justifying retaining `AVX-512` via dynamic runtime dispatch rather than removing it.

## 5. Iterative Refinement Benchmark & Accuracy Audit (`v4.0`, Slurm Job `1971` on `worker01`, 2026-12-07)
- **Raw Logs**: `logs/v4_refine_nrhs1_worker01.csv` (12 matrices x 3 thread counts = 36 rows), `logs/v4_refine_nrhs3_worker01.csv` (7 matrices x 3 thread counts = 21 rows).
- **Geometric Mean Speedups vs. Native `IterRefine` (`maxIterRefineSteps = 2, autoSkipIterRefine = 0`)**:
  - **`nRhs = 1`**:
    - `T = 8`: `Ext-Legacy (1e-20)` = **2.76x** | `Ext-Improved` = **2.95x**
    - `T = 16`: `Ext-Legacy (1e-20)` = **3.47x** | `Ext-Improved` = **3.68x**
    - `T = 32`: `Ext-Legacy (1e-20)` = **3.54x** | `Ext-Improved` = **3.90x**
    - Overall: `Ext-Legacy` = **3.24x** | `Ext-Improved` = **3.49x**
  - **`nRhs = 3`**:
    - `T = 8 / 16 / 32`: `Ext-Legacy` = **2.47x / 3.37x / 3.59x** | `Ext-Improved` = **2.16x / 3.03x / 3.62x** (note: at `T = 8, 16`, `Ext-Improved` performs 1~2 accepted accuracy-improving steps on `cond-mat-2005`, `pa2010`, and `CurlCurl_3` where `Native` and `Ext-Legacy` falsely roll back at step 0!).
- **Notable Matrix Highlights (`T = 32, nRhs = 1`)**:
  - `2551_Long_Coup_dt6` (`n = 1.47M, nnz = 44.3M`): `NatIR = 4629.5 ms` (`berr = 2.67e-15`, 2 steps) -> `ExtLeg = 1726.7 ms` (**2.68x**, 2 steps) -> `ExtImp = 1151.0 ms` (**4.02x**, 1 step, `berr = 7.52e-16`).
  - `2896_Spielman_k300` (`n = 9.05M, nnz = 18.1M`): `NatIR = 2294.7 ms` -> `ExtLeg = 431.1 ms` (**5.32x**) -> `ExtImp = 286.8 ms` (**8.00x**).
  - `1882_ecology1` (`n = 1.00M`): `NatIR = 135.4 ms` (wasted step + rollback) -> `ExtImp = 12.89 ms` (**10.50x**, `berr = 6.51e-16`).
  - `2395_cond-mat-2005` (`nPert = 2,394`): `NatIR = 94.6 ms` (false rollback on unscaled residual, stuck at `eta = 1.32e-03`) -> `ExtImp = 26.1 ms` (**3.62x**, 2 accepted steps, `eta = 1.64e-18` — **15 orders of magnitude more accurate**).
  - `2619_pa2010` (`nPert = 5,441`): `NatIR = 78.9 ms` -> `ExtImp = 14.2 ms` (**5.55x**, `eta = 4.79e-20`).
  - `2282_mouse_gene` (`nnz = 14.5M` dense): `NatIR = 1024.1 ms` -> `ExtImp = 318.4 ms` (**3.22x**, 2 steps).

---

## v5.0 鍐呴儴闆嗘垚濂戠害鍚堣銆佺瀵嗛潰鏉?SVE 寰唴鏍搞€佸 NUMA 浜插拰鎬т笌绗﹀彿缂撳瓨鎷嗗垎锛?026-12-08锛?
### 1. 浼樺寲鐩爣涓庡绾︾孩绾?閽堝鍗庝负鍐呴儴 ARM64锛?60 鏍?/ 4-NUMA / `g++ 10.3.1 -std=c++17 -O2 -Wall -Wextra -Werror`锛変唬鐮佺骇闆嗘垚鍙嶉锛坄v4-浠ｇ爜闆嗘垚缁撴灉涓庡弽棣?md`锛変笌 NCSolver 3.7.3 ABI 婕旇繘锛屽畬鎴?5 椤规牳蹇冨崌绾э細
1. **C++17 闆跺憡璀︿笌 3.7.3 ABI 鍚堣**锛氭浛鎹?`std::atomic_ref<double>` 涓?C++17 鏃犻攣 `uint64_t` CAS锛涙竻闄?`ctx->reserved[]` 鍏ㄩ儴璇诲啓锛涢€氳繃 `-std=c++17 -O2 -Wall -Wextra -Werror` 涓?`-O3` 闆跺憡璀﹂獙璇併€?2. **澶?NUMA 鏈湴鍖?`AffinityPolicy::Auto`**锛氬綋 `numNumaNodes > 1` 涓?`T <= localNumaPhysCores` 鏃讹紝涓ョ璺?NUMA 鏁ｅ垪锛屽叏閮ㄧ嚎绋嬮檺鍒跺湪璋冪敤鑰呮墍鍦?NUMA 鑺傜偣鍐咃紙鏀寔 `NCS_EXTERNAL_LDL_AFFINITY=auto|local|spread|on|off`锛夈€?3. **ARM64 `k_sve` 涓庡绋犲瘑闈㈡澘寰唴鏍稿崌绾?*锛氳ˉ榻?`k_sve` 8-row 脳 VL GEMM銆?-col GEMM^T銆?-col TRSM 涓庢樉寮?SVE `diagInv`/`2x2`锛涘湪 `k_sve`/`k_avx512`/`k_avx2` 涓紩鍏?256 琛?L1 椹荤暀 `tmp256` + 4-col 澶栧惊鐜紙娑堥櫎瀹界瀵嗛潰鏉?L1 dTLB 鎶栧姩锛夊強 `kBlock=512` L1 鍒嗗潡銆?4. **`SymbolicPlan` / `NumericAux` 缂撳瓨鎷嗗垎**锛氱鍙风粨鏋勭嫭绔嬬紦瀛橈紙璺?`Factorize()` 100% 澶嶇敤锛夛紝绉婚櫎 `permScale` 鎷疯礉锛屽ぇ瑙勬ā `inGatherIdx` 骞惰鏋勫缓銆?5. **椤跺眰 `bigNodes` 鍧囪　鍒嗛厤涓庡悓灞傚苟琛?*锛歚SplitBlockRange` 淇涓婂彇鏁村鑷寸殑绾跨▼绌鸿浆 bug锛涘悓灞傚 `bigNodes` 鍓嶄唬骞惰 `L22` TRSV銆佸洖浠ｆ寜鍥㈤槦骞惰锛堟€诲睆闅滄暟鐢?`2B` 闄嶈嚦 `2`锛夈€?
### 2. 娴嬭瘯鐜涓庡綊妗ｆ棩蹇?- 鏈哄櫒锛歚master`锛圓MD EPYC 9T24 32C/64T, 1 NUMA, 4脳32 MiB L3, 250 GB RAM锛涘洜闃块噷浜戞寜閲忚绠楄妭鐐逛綑棰濆埌鏈?`InstanceExpired`锛屽湪杞昏浇鍏变韩 `load~2.2` 鐨?`master` 涓婂畬鎴愬弻鍙ｅ緞瀹炴祴锛夈€?- 缂栬瘧锛歚g++ -std=c++17 -O3 -Wall -Wextra -Werror -march=x86-64 -mtune=generic`锛堝悓姝ラ獙璇?`-O2` 闆跺憡璀︼級銆?- 鍘熷鏃ュ織锛歚logs/v5.0/v5_core14_16t_r1.csv`, `logs/v5.0/v5_fast6_8t_r1.csv`, `logs/v5.0/v5_fast6_32t_r1.csv`, `logs/v5.0/v5_fast6_16t_r4.csv`, `logs/v5.0/v5_fast6_16t_r17.csv`, `logs/v5.0/v5_fast6_16t_det1.csv`銆?
### 3. 姹囨€荤粨鏋滐紙鍙屽彛寰勶細绋虫€?vs 閲嶅垎瑙ｅ悗棣栨姹傝В锛?| 娴嬭瘯鍦烘櫙 | 鐭╅樀鏁?| 绾跨▼ | nRhs | det | 绋虫€佸嚑浣曞钩鍧囧姞閫?| 閲嶅垎瑙ｉ娆″嚑浣曞钩鍧囧姞閫?| 棣栨/绋虫€佷繚鎸佺巼 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 鏍稿績闆嗭紙鍚?Cube_Coup_dt0锛?| 14 | 16 | 1 | 0 | **3.76x** | **3.65x** | **97.1%** |
| 鏍稿績闆嗭紙13 鐭╅樀锛?| 13 | 16 | 1 | 0 | **3.89x** | **3.76x** | **96.7%** |
| 鎵╁睍鎬э紙8t锛?| 6 | 8 | 1 | 0 | **3.65x** | **3.52x** | **96.4%** |
| 鎵╁睍鎬э紙32t锛?| 6 | 32 | 1 | 0 | **3.17x** | **3.22x** | **101.6%** |
| 澶氬彸绔」锛坣Rhs=4锛?| 6 | 16 | 4 | 0 | **5.51x** | **5.45x** | **98.9%** |
| 澶氬彸绔」锛坣Rhs=17锛?| 6 | 16 | 17 | 0 | **4.93x** | **4.93x** | **100.0%** |
| 纭畾鎬у苟琛岋紙浜岃繘鍒朵竴鑷?6/6锛?| 6 | 16 | 1 | 1 | **3.44x** | **3.58x** | **104.1%** |
