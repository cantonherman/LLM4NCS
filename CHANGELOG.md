## [v5.1] - 2026-12-09

### 鍙樻洿鎽樿锛堥拡瀵瑰唴閮ㄥ弻骞冲彴 v5.0 闆嗘垚鍙嶉鐨勬牴鍥犱慨澶嶄笌浜や粯鍚堣锛?鍩轰簬鍗庝负鍐呴儴鐙崰璁＄畻鑺傜偣锛坅arch64 160C 4-NUMA + x86 Xeon Platinum 8378C 76C 2-NUMA锛夌殑 `v5` vs `v4` 瀹炴祴鍙嶉锛屽畾浣嶅苟褰诲簳淇 4 绫婚€€鍖栨牴鍥犲強鍏ㄩ儴鍚堝叆绾㈢嚎锛堜紭鍏堜繚闅?x86 鏈€浼樻€ц兘锛屽悓鏃舵秷闄?ARM64 SVE 鍔ｅ寲锛夛細

### 鍙樻洿鏂囦欢娓呭崟锛堢浉瀵?v5.0锛?- `src/platform_arch.hpp`锛?  - 淇澶?NUMA 缁戞牳閫€鍖栵細`AffinityPolicy::Auto` 鍦ㄦ墍鏈夊 NUMA 绯荤粺锛坄numNumaNodes > 1`锛屽寘鎷?2 璺?Xeon 8378C 涓?4-NUMA aarch64锛変笂**瀹屽叏涓嶇粦鏍?*锛堢瓑鍚?`off`锛屼繚鐣?100% 璺ㄨ矾鑱氬悎鍐呭瓨甯﹀涓庤仛鍚?L3 缂撳瓨锛夛紱浠呭湪鍗?NUMA 澶?CCD 鏈哄櫒锛堝鍗曡矾 AMD EPYC锛変笖 `T <= totalPhysCores / 2` 鏃跺仛 L3 鏁ｅ垪銆?  - 鎭㈠ `SpinBarrier` 鑷棆璁℃暟 `4096` 浠ュ噺灏戠嫭鍗犺绠楄妭鐐瑰皬鍥剧煩闃典笂鐨勮繃鏃?`sched_yield`銆?  - 鐜鍙橀噺缁熶竴鏇村悕涓?`NCS_LDL_BACKSOLVE_AFFINITY` / `NCS_LDL_BACKSOLVE_VERBOSE`锛堜繚鐣欏師 `NCS_EXTERNAL_LDL_*` 鍏滃簳鍏煎锛夈€?- `src/simd_kernels.hpp`锛?  - **褰诲簳绉婚櫎 `L21GemvScatter1` 涓殑 `tmp256[256]` L1 鍐欏洖寰幆**锛堣寰幆鍦ㄥ闈㈡澘涓婃瘡 4 鍒楅澶栧紩鍏?50% L1 璇诲啓鎸囦护锛屽鑷?Ice Lake 鍗?512-bit 鍐欑鍙ｄ笌 ARM64 SVE 鍐欑绾块ケ鍜岋紝浜︽槸 SVE 鎱簬 NEON 16% 鐨勪富鍥狅級銆?  - **x86 AVX-512 鍗囩骇**锛歚k_avx512::L21GemvScatter1` 鍗囩骇涓?*绾瘎瀛樺櫒 128-row 脳 4-col 寰唴鏍?*锛?6 涓?ZMM 绱姞鍣?+ 4 涓箍鎾瘎瀛樺櫒 = 20/32 ZMM锛宍objdump` 楠岃瘉闆舵爤婧㈠嚭銆佸叏鍐呭瓨鎶樺彔 `vfmadd231pd`锛屽崟鍒楄繛缁祦寮忚闂?1 KB锛孴LB 鏌ユ壘鍑忓崐锛? 4 鍒楀叏闆跺揩閫熻烦杩囷紱`k_avx512::L21TransGatherGemv1` 浠呭湪 `cnt > 2048 && m > 16` 鏃跺惎鐢?`kBlock=2048` L1 鍒嗗潡锛堜腑灏忛潰鏉块浂棰濆寮€閿€锛夈€?  - **ARM64 SVE 鍏ㄩ潰淇**锛歚k_sve::L21GemvScatter1` 鏀逛负绾瘎瀛樺櫒 `8*vl 脳 4-col`锛堥浂 L1 婧㈠嚭锛夛紱`UnitLowerTrsv1`/`UnitLowerTransTrsv1`/`L21TransGatherGemv1` 涓诲惊鐜媶鍒嗕负婊″悜閲忛潪鍚堝苟璋撹瘝 `svptrue_b64()` + `svmla_f64_x`/`svmls_f64_x` + 鍗曟灏鹃儴鎺╃爜锛沗L21TransGatherGemv1` 鍦?`cnt <= 4096` 鏃跺崟瓒熷綊绾︼紙娑堥櫎楂橀 `svaddv_f64` 姘村钩褰掔害寮€閿€锛夈€?  - 瀹屾暣淇濈暀 `v5.0` 澶氬彸绔」锛?-col TRSM銆?-row 脳 VL SVE GEMM 绛夛級20%锝?8% 鐨勫疄娴嬫敹鐩娿€?  - 鍏ㄩ儴 16 澶?`std::memset` 鏇挎崲涓?`std::fill_n`锛涚幆澧冨彉閲忔洿鍚嶄负 `NCS_LDL_BACKSOLVE_ISA`銆?- `src/solve_plan.hpp`锛?  - 鎭㈠ `FactorPlan::permScale` 缂撳瓨锛屽湪 `BuildNumericPlan` 涓 `n >= 65536` **骞惰鏋勫缓**锛堣€楁椂 `< 0.2 ms`锛夛紝娑堥櫎绋虫€佹眰瑙ｄ腑 `f.rhsScale[f.permInv[p]]` 鐨勪簩娆￠殢鏈鸿瀛橈紙淇 `ecology1`銆乣mario002` 绛夊甫缂╂斁绋€鐤忓浘绋虫€侀€€鍖栵級锛屽悓鏃跺畬鏁翠繚鐣?`SymbolicPlan` 閲嶅垎瑙?100% 澶嶇敤鏀剁泭銆?  - 鎭㈠ `isBigNode` 鍗曡妭鐐归槇鍊?`16384`锛涘鍥炰唬鍚屽眰澶?`bigNodes` 澧炲姞璐熻浇鍧囪　鍒ゅ畾 `bwdBigBalanced`锛堜粎宸ヤ綔閲忓亸宸?鈮?5% 鏃跺惎鐢ㄥ洟闃熷垎缁勶紱闈炲潎琛″ぇ鑺傜偣淇濇寔鍏ㄧ嚎绋嬪崗浣?`SplitBlockRange` + 寤惰繜骞惰 `L22^T` TRSV锛岄伩鍏嶇嚎绋嬮ゥ楗匡級銆?  - 鍏ㄩ儴 9 澶?`std::memset` 鏇挎崲涓?`std::fill_n`锛涚幆澧冨彉閲忔洿鍚嶄负 `NCS_LDL_BACKSOLVE_DETERMINISTIC`銆?- `src/ncs_ext_backsolve.cpp`锛氭浛鎹㈡畫浣?1 澶?`std::memset` 涓?`std::fill_n`锛涘悓姝ユ敞閲娿€?- `SHA256SUMS`锛氳褰曟牳蹇?3 澶存枃浠舵牎楠屽拰渚涘唴閮ㄥ悓姝ユ牳楠屻€?
### 鍚堝叆绾㈢嚎鏍￠獙
- `grep -n "memset" src/platform_arch.hpp src/simd_kernels.hpp src/solve_plan.hpp`锛?*0 澶勫懡涓?*銆?- `OPT_LEVEL=O2 ./build.sh` 涓?`OPT_LEVEL=O3 ./build.sh`锛坄-std=c++17 -Wall -Wextra -Werror`锛夛細**闆跺憡璀﹂€氳繃**銆?
---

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
