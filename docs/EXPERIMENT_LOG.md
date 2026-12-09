# Experiment & Architecture Decision Log

## 1. Baseline Benchmark (`v3.1-baseline`, Slurm Job `1762` on `worker01`, 2026-12-04)
- **Node**: Exclusive `worker01` (AMD EPYC 9T24, 32C/64T, Zen 4 AVX-512, 4x32 MiB L3 CCD, 247 GiB RAM, `Swap=0B`).
- **Raw Data**: `logs/v3.1/results_30_worker01.csv`, `logs/v3.1/results_multirhs_worker01.csv`, `logs/v3.1/acceptance_table_30.csv`.
- **Results**:
  - `nRhs = 1` (85 verified cases across 29 matrices): **4.08x** (8t), **4.30x** (16t), **4.49x** (32t), overall **4.29x** geomean speedup.
  - `nRhs = 3, 17`: **3.24x ~ 4.59x** geomean speedup.
  - Deterministic parallel mode (`Send-Buffer Pull`): `memcmp == 0` across all runs, **1.59x ~ 19.58x** faster than native `deterministicParallel = true`.

## 2. Hardware-Specific vs. Algorithmic Ablation Study (Slurm Job `1768` on `worker01`, 2026-12-05)
- **Raw Data**: `logs/v3.1/ablation_v3_1_worker01.csv` (296 benchmark rows across 7 matrices x 7 `.so` variants).
- **Key Findings**:
  1. **Algorithmic & Scheduling Dominance (75%~85% of total speedup)**: Pure portable `V6_pure_algo_v3` (`-march=x86-64-v3`, no AVX-512, no CCD affinity, no prefetch) still achieved **3.13x (8t) / 4.11x (16t) / 4.90x (32t)** over native (`nRhs=1`) and **2.00x / 2.93x / 3.61x** (`nRhs=17`).
  2. **SIMD Register-Blocked Micro-Kernels (+19% at 32t to +47% at 1t/8t)**: Hand-unrolled 4-column TRSV and register-blocked `L21` / `L21^T` give major gains on medium/dense panels (`mouse_gene`, `Ga19As19H42`, `CurlCurl_2`) when memory channels are not yet saturated. Motivated building dedicated 4-col/register-blocked `AVX2+FMA` and `ARM64 NEON/SVE` backends alongside `AVX-512`.
  3. **CCD Affinity Nuance**: Useful at `T=8` (+1.5%, spreading 8 threads across all 4 memory controllers) and on multi-NUMA systems, but slightly counterproductive (-2.0% to -4.5%) at `T=16, 32` on a single-NUMA node. Motivated `AffinityPolicy::Auto`.
  4. **Software Prefetch & Spin-Wait**: Within +/-1% on dedicated nodes; retained via portable `__builtin_prefetch` and architecture-native spin-pause (`pause` / `yield`) with `sched_yield()` backoff.

## 3. Audit of Legacy Iterative Refinement (`/home/lx/refine.txt`, 2026-12-07)
- **Empirical Findings**:
  1. **Bug — Unchecked Final Refinement Step**: `while (iterRefCnt < maxSteps)` applies `sol += delta` on step `maxSteps - 1` and exits without evaluating `x^{(maxSteps)}` or rolling back if degraded.
  2. **Defect — Unscaled 2-Norm Residual (`||b - Ax||_2 / ||b||_2`) & `1e-20` Threshold**: On `ecology1` (`||A||||x|| >> ||b||`), initial `berr = 7.47e-16` is already machine precision, yet unscaled `resNorm = 403.5` triggers a needless refinement step that degrades residual to `4630.7`. Furthermore, default `iterRefineThreshold = 1e-20 < DBL_EPSILON` forces all `maxSteps` even when `firstRes = 4.09e-17` and `firstBerr = 6.34e-17`.
  3. **Defect — Missing Stagnation & Nullspace Guard**: On singular perturbed systems, stagnant steps run until `maxSteps` and linearly inflate nullspace components (`1e6 -> 6e6`).
  4. **Performance Bottlenecks**: Two separate full-matrix passes over `U` (`ComputeResidualUpperCsr` + `ComputeBerrUpperCsr`), solving all `nRhs` columns instead of `nActiveRhs`, and serial two-pass `std::copy` + `Axpy`.

## 4. Cross-Architecture Multi-ISA Benchmark (`v4.0`, Slurm Job `1971` on `worker01`, 2026-12-07)
- **Build Configuration**: Portable `-O3 -march=x86-64 -mtune=generic` (`libncs_ext_backsolve.so`), runtime dispatch via `GetSimdKernels()`, `NCS_EXTERNAL_LDL_AFFINITY=auto`.
- **Raw Logs**: `logs/v4.0/v4_isa_nrhs1_worker01.csv`, `logs/v4.0/v4_isa_nrhs17_worker01.csv`.
- **Geometric Mean Speedups vs. Native `libNCSolver.so` (`maxIterRefineSteps = 0`)**:
  - **`nRhs = 1` (10 matrices, 30 cases)**:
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
  - For `nRhs = 1` (indirect gather/scatter bound), `AVX2+FMA` matches/slightly edges out `AVX-512` on sparse panels (`4.42x` vs `4.28x` at 32t), ensuring older x86 CPUs without AVX-512 suffer zero performance loss.
  - For `nRhs = 17` (dense row-major inner loops), `AVX-512` delivers an additional **+28%** geomean speedup over `AVX2` (`3.26x` vs `2.56x`).

## 5. Iterative Refinement Benchmark & Accuracy Audit (`v4.0`, Slurm Job `1971` on `worker01`, 2026-12-07)
- **Raw Logs**: `logs/v4.0/v4_refine_nrhs1_worker01.csv` (36 rows), `logs/v4.0/v4_refine_nrhs3_worker01.csv` (21 rows).
- **Geometric Mean Speedups vs. Native `IterRefine` (`maxIterRefineSteps = 2, autoSkipIterRefine = 0`)**:
  - **`nRhs = 1`**: `T = 8 / 16 / 32`: `Ext-Legacy (1e-20)` = **2.76x / 3.47x / 3.54x** | `Ext-Improved` = **2.95x / 3.68x / 3.90x** (overall **3.49x**).
  - **`nRhs = 3`**: `T = 8 / 16 / 32`: `Ext-Legacy` = **2.47x / 3.37x / 3.59x** | `Ext-Improved` = **2.16x / 3.03x / 3.62x**.
- **Notable Matrix Highlights (`T = 32, nRhs = 1`)**:
  - `2551_Long_Coup_dt6`: `NatIR = 4629.5 ms` -> `ExtImp = 1151.0 ms` (**4.02x**, `berr = 7.52e-16`).
  - `2896_Spielman_k300`: `NatIR = 2294.7 ms` -> `ExtImp = 286.8 ms` (**8.00x**).
  - `1882_ecology1`: `NatIR = 135.4 ms` -> `ExtImp = 12.89 ms` (**10.50x**, `berr = 6.51e-16`).
  - `2395_cond-mat-2005`: `NatIR = 94.6 ms` (false rollback, `eta = 1.32e-03`) -> `ExtImp = 26.1 ms` (**3.62x**, `eta = 1.64e-18`).

## 6. Internal Integration Contract Compliance, Dense/SVE Kernels, NUMA-Local Affinity & SymbolicPlan Split (`v5.0`, 2026-12-08)
- **Motivation**: Driven by internal ARM64 (160-core / 4-NUMA / `g++ 10.3.1 -std=c++17 -O2 -Wall -Wextra -Werror`) code-level integration feedback and NCSolver 3.7.3 ABI (`hasMatrix` at offset `+4`).
- **Key Upgrades**:
  1. **C++17 Zero-Warning & 3.7.3 ABI Compliance**: Replaced `std::atomic_ref<double>` with C++17 lock-free `uint64_t` CAS; removed all `ctx->reserved[]` reads/writes; verified zero warnings under `-std=c++17 -O2 -Wall -Wextra -Werror` and `-O3`.
  2. **Multi-NUMA Local `AffinityPolicy::Auto`**: When `numNumaNodes > 1` and `T <= localNumaPhysCores`, keeps all threads strictly inside the caller's NUMA node instead of scattering across 4 NUMA nodes (`NCS_EXTERNAL_LDL_AFFINITY=auto|local|spread|on|off`).
  3. **ARM64 `k_sve` & Wide Dense-Panel Micro-Kernels**: Added 8-row x VL GEMM, 4-col x VL GEMM^T, 4-col TRSM, and explicit SVE `diagInv`/`2x2` to `k_sve`; added 256-row L1-resident `tmp256` + 4-col outer sweep to `k_sve`/`k_avx512`/`k_avx2` (eliminating L1 dTLB thrashing on wide dense panels) and `kBlock=512` L1 tiling.
  4. **`SymbolicPlan` / `NumericAux` Cache Split**: Reuses 100% of symbolic schedule across repeated `Factorize()` calls; eliminates `permScale` allocation/copy; parallelizes `inGatherIdx` for `n >= 262144`.
  5. **Balanced `bigNodes` & Multi-`bigNode` Level Parallelism**: Fixed ceiling idle-thread bug (`SplitBlockRange`); parallelized forward `L22` TRSV and backward team-parallel `L21^T`/`w`-reduction/`L22^T` TRSV across independent `bigNodes` (reducing barriers from `2B` to `2`).
- **Environment & Raw Logs**:
  - Node: `master` (AMD EPYC 9T24 32C/64T, 1 NUMA, 4x32 MiB L3, 250 GB RAM, light shared load `~2.2`; postPaid workers unavailable due to `InstanceExpired`).
  - Logs: `logs/v5.0/v5_core14_16t_r1.csv`, `logs/v5.0/v5_fast6_8t_r1.csv`, `logs/v5.0/v5_fast6_32t_r1.csv`, `logs/v5.0/v5_fast6_16t_r4.csv`, `logs/v5.0/v5_fast6_16t_r17.csv`, `logs/v5.0/v5_fast6_16t_det1.csv`.
- **Dual-Metric Summary (Steady-State vs. First-Solve After Re-Factorize)**:

| Suite | Matrices | Threads | nRhs | det | Steady Geomean | Re-Factorize 1st Geomean | Retention (1st / Steady) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Core (incl. `Cube_Coup_dt0`) | 14 | 16 | 1 | 0 | **3.76x** | **3.65x** | **97.1%** |
| Scaling (`8t`) | 6 | 8 | 1 | 0 | **3.65x** | **3.52x** | **96.4%** |
| Scaling (`32t`) | 6 | 32 | 1 | 0 | **3.17x** | **3.22x** | **101.6%** |
| Multi-RHS (`nRhs=4`) | 6 | 16 | 4 | 0 | **5.51x** | **5.45x** | **98.9%** |
| Multi-RHS (`nRhs=17`) | 6 | 16 | 17 | 0 | **4.93x** | **4.93x** | **100.0%** |
| Deterministic (`det=1`, 6/6 bit-exact) | 6 | 16 | 1 | 1 | **3.44x** | **3.58x** | **104.1%** |

---

## v5.1 鍐呴儴鍙屽钩鍙伴€€鍖栨牴鍥犱慨澶嶄笌闆?memset 浜や粯锛?026-12-09锛?
### 1. 鍐呴儴鍙嶉閫€鍖栨牴鍥犲綊鍥?1. **澶?NUMA 寮哄埗鍗曡妭鐐圭粦鏍革紙鏈€涓昏閫€鍖栭」锛?*锛氬垎瑙ｉ樁娈电敱鏈粦鏍?OpenMP 棣栨鍐欏叆锛屽洜瀛愭暟鎹垎鏁ｅ湪澶?NUMA 鑺傜偣锛坸86 2 鑺傜偣 55%/45%锛宎arch64 4 鑺傜偣 23%/34%/14%/29%锛夈€倂5.0 灏?16 绾跨▼寮哄埗閿佸湪鍗?NUMA 鑺傜偣锛屽鑷?2 璺?Xeon 8378C 鑱氬悎鍐呭瓨甯﹀涓?L3 鍑忓崐锛? 澶х煩闃甸€€鍖栬嚦 1.28x锛夛紝骞跺紩鍙戣皟鐢ㄧ嚎绋嬩笌宸ヤ綔姹犺法 NUMA 鑷棆灞忛殰鎶栧姩锛堝皬鍥鹃€€鍖?15%~84%锛夈€傚唴閮?搂4.5 宸茶瘉瀹炰笉缁戞牳鍦ㄥ弻骞冲彴鍧囨渶蹇紙aarch64 -18%銆亁86 -11%锛夈€?2. **`L21GemvScatter1` 涓?`tmp256[256]` L1 鍐欏洖寮€閿€**锛氭瘡 4 鍒楀鍔?50% L1 璇诲啓鎸囦护锛屽鑷?Ice Lake 鍗?512-bit 鍐欑鍙ｄ笌 SVE 鍐欑绾块ケ鍜岋紙鐩存帴瀵艰嚧 SVE 鎱簬 NEON 16%锛夛紱澶栧姞 `k_sve::L21TransGatherGemv1` 鍦?`512` 姝ラ暱鍐呴珮棰戣皟鐢?`svaddv_f64` 鍙婂悎骞惰皳璇?`svmla_f64_m`銆?3. **绉婚櫎 `permScale` 寮曞彂绋虫€佷簩娆￠殢鏈?Gather**锛氬甫缂╂斁鐨勭█鐤忕煩闃碉紙濡?`ecology1`锛夋瘡娆℃眰瑙ｅ鍑?`n` 娆￠殢鏈鸿鍙?`rhsScale[permInv[p]]`銆?4. **鍥炰唬闈炲潎琛″悓灞傚 `bigNodes` 闈欐€佸垎缁?*锛氬伐浣滈噺鐩稿樊鏁板€嶇殑鍏勫紵澶ц秴鑺傜偣鍧囧垎绾跨▼瀵艰嚧涓ラ噸闀垮熬绛夊緟銆?
### 2. v5.1 淇涓庡悎瑙勬牎楠?- **澶?NUMA 浜插拰鎬?*锛歚AffinityPolicy::Auto` 鍦ㄥ叏閮ㄥ NUMA 绯荤粺锛坄numNumaNodes > 1`锛夊畬鍏ㄤ笉缁戞牳锛堢瓑鍚?`off`锛夛紝浠呭崟 NUMA 澶?CCD 鏋舵瀯鍦?`T <= physCores/2` 鏃跺仛 L3 鏁ｅ垪锛涙仮澶?`SpinBarrier` 鑷棆璁℃暟 `4096`銆?- **寰唴鏍稿崌绾э紙x86 浼樺厛 + SVE 淇锛?*锛氬交搴曠Щ闄?`tmp256` L1 鍐欏洖锛泋86 AVX-512 鍗囩骇涓虹函瀵勫瓨鍣?128-row 脳 4-col锛?0/32 ZMM 闆舵孩鍑恒€乣vfmadd231pd` 鍐呭瓨鎶樺彔锛? `cnt > 2048` L1 鍒嗗潡锛汚RM64 SVE 鏀逛负绾瘎瀛樺櫒 `8*vl` + 婊″悜閲忛潪鍚堝苟璋撹瘝 `svptrue_b64()`/`svmla_f64_x` + `cnt <= 4096` 鍗曡稛褰掔害锛涘畬鏁翠繚鐣欏鍙崇椤?20%~28% 鏀剁泭銆?- **缂撳瓨涓庤皟搴?*锛氭仮澶嶅苟琛屾瀯寤?`permScale`锛堜繚鐣?`SymbolicPlan` 閲嶅垎瑙?100% 澶嶇敤锛夛紱鎭㈠ `isBigNode` 鍗曡妭鐐归槇鍊?`16384` 骞朵互 `bwdBigBalanced` 瀹堝崼鍥炰唬鍒嗙粍骞惰銆?- **鍚堝叆绾㈢嚎**锛氭牳蹇?3 澶存枃浠堕浂 `std::memset`锛堝叏閮ㄦ敼涓?`std::fill_n`锛夛紱鐜鍙橀噺缁熶竴涓?`NCS_LDL_BACKSOLVE_*`锛堜繚鐣欐棫鍚嶅厹搴曪級锛沗-std=c++17 -O2/-O3 -Wall -Wextra -Werror` 闆跺憡璀﹂€氳繃銆?- **褰掓。鏃ュ織**锛歚logs/v5.1/`銆乣SHA256SUMS`銆?