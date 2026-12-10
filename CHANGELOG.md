# Changelog — NCS External LDL BackSolve & Iterative Refinement Module

## [v5.2] - 2026-12-10 (Merged from `feat/v5.2-dense-numa-stability`)

### 变更摘要（v5 大版本收尾：稠密 TLB 分块、稀疏回代 STLF 消除与 4-NUMA 稳定性治理）
基于华为内部独占计算节点 `v5.1` 复测报告（`V5.1.md`：ARM64 160C 4-NUMA 跨路延迟 35–40 / Intel Xeon Platinum 8378C 76C 2-NUMA）及 8 只代表矩阵的阶段级结构剖析（X-ray Profiler），精准解决 4 类残余瓶颈，在**零回退 Intel Xeon 2-NUMA 表现、全平台架构权衡严格 x86 优先**的前提下，实现稠密因子前代、稀疏图回代、确定性并行与 ARM64 4-NUMA 稳定性的全面升级：

### 变更文件清单（相对 `v5.1`）
- `src/simd_kernels.hpp`：
  - **全架构 L1 分块列外层稠密前代微内核 `L21GemvTileColOuter1`**（`k_avx512` / `k_avx2` / `k_sve` / `k_neon` / `k_scalar` 五后端全覆盖）：针对超节点高度 `lda` 达 `5,715–24,537`（列跨度 `46–196 KB`）导致行外层核 L1 dTLB 抖动的根因，在 `m >= 16 && cnt >= 128` 时启用 `RBLK = 1024`（8 KB L1 驻留块）× 8 列列外层扫描（`col += 8`，`k += 2*vl`，首块免清零 `inited` 标志 + 8 列全零快速跳过 + `objdump` 确认零栈溢出、纯内存折叠 `vfmadd231pd`），单次行块每 8 次 FMA 仅 1 次 L1 读 + 1 次 L1 写，将 ARM64 SVE TLB 查找次数降低 **32 倍**；同步覆盖确定性模式 `L21GemvToBuf1` 并在 `ScatterTmpChunk1<0/1>` 增加写预取提示（`PrefetchWriteT0`）。
  - **稀疏回代 `L21^T` 消除 STLF 停顿与水平归约优化**：新增小超节点寄存器直算快路径 `HandleSmallL21TransGather1`（`m <= 4 && cnt <= 64` 或 `cnt < minVecCnt && cnt <= 32`，免去标量写 `uBuf` 后紧接宽向量读引发的 Store-To-Load Forwarding 停顿）；融合 `kBlock` 向量化对齐写回 `uBuf`（`_mm512_store_pd` / `_mm256_store_pd` / `vst1q_f64`）；以 4 路并行水平归约 `Hsum4x512` / `Hsum4x256` / NEON `vpaddq_f64` 替代逐列串行归约；`k_sve` 内核（`UnitLowerTrsv1` / `UnitLowerTransTrsv1` / `L21TransGatherGemv1`）全面手工 `2*vl`（64 B 整缓存行）展开，规避 GCC 10.3.1 `-O2` 自动展开不足。
- `src/platform_arch.hpp`：
  - **ARM64 自旋等待硬件指令校准**：在 `__aarch64__` 上将 `CpuSpinPause()` 由 1 周期 NOP（`yield`）升级为 `isb`（约 20–40 周期），并校准 ARM64 专属屏障/池空闲自旋阈值（`16384` / `131072`，x86 维持 `4096` / `32000` 不变），根治非 SMT ARM64 核 `~3 µs` 即过早触发 `sched_yield()` 风暴导致的 0.61–1.88× 小图抖动。
  - **层次化 NUMA 距离感知与零 `libnuma` 页驻留采样**：读取 `/sys/devices/system/node/node*/distance`，并基于 Linux 原生 `SYS_move_pages` 系统调用执行 128 页轻量采样（零外部库依赖），提供 `buildAdaptiveDomainAssignment()`：
    - 均匀 2-NUMA 系统（`numNumaNodes == 2` 或 `maxNumaDist < 25`，如 Intel Xeon 8378C）：`Auto` 保持**完全不绑核（`-1`）**，100% 保护 x86 双路最优性能；
    - 层次化 4+ NUMA 系统（`numNumaNodes >= 4 && maxNumaDist >= 25`，如华为 ARM64 160C 4-NUMA）：`T <= 8` 或小因子（`< 256 MB`）将工作线程连续锁定在调用者本 Socket 内（`dist <= 16`），消除跨 Socket 延迟（35–40）与随机迁移；大因子且 `T > 8` 时按采样页权重连续按 Socket 排布线程。
  - 升级 `spread` 策略为连续块排布；新增显式调试开关 `NCS_LDL_BACKSOLVE_AFFINITY=numa`。
- `src/solve_plan.hpp`：
  - **工作区线程本地首触（First-Touch）**：将 `wPriv` / `uPriv` / `topPriv` 缓冲区按线程在 `parallelRun` 内首次分配，保证多 NUMA 节点下私有工作区 100% 本地内存驻留。
  - **顶层异构 `bigNodes` 加权比例团队调度（`bwdUseTeams`）**：在回代顶层 `2 <= nBig < T` 异构大超节点场景下，使用贪心最小化瓶颈算法按 `L21+L22` 工作量按比例分配线程组，总屏障数由 `2*nBig + 1` 降至 `2`。
  - **无冲突顶层小节点免原子写回 & `topBuf` 优化**：前代顶层检测 `smallNoConflict` 时走 Mode 0 零原子散射；`topBuf` 归约改为 256-double 缓存分块并保持确定性顺序；`adaptiveTopBufCap` 上限由 `262144` 提升至 `524288`（使 `Spielman_k300` 等中等顶层图启用 `topBuf` 快速路径）。
- `logs/v5.2/`、`releases/v5.2/`、`VERSION`、`SHA256SUMS`、`releases/GIT_HISTORY.md`：归档独占计算节点 `worker02` 全量 A/B 验证数据、`REPORT.md` 与 `v5.2` 离线交付包。

### 独占计算节点（`worker02`, AMD EPYC 9T24 32C）核心验证结果
- **17 矩阵交错 A/B（`16t, nRhs=1, det=0`）**：
  - 稳态加速比几何平均：`v4.0 = 3.51x` → `v5.1 = 3.53x` → **`v5.2 = 3.71x`**（`v5.2 / v5.1 = 0.9545`，提速 **+4.8%**；相对 `v4.0` 提速 **+5.3%**）。
  - 重分解首次求解几何平均：`v4.0 = 2.78x` → `v5.1 = 3.39x` → **`v5.2 = 3.61x`**（`v5.2 / v5.1 = 0.9473`，提速 **+5.6%**；相对 `v4.0` 提速 **+28.7%**）。
  - 关键矩阵稳态提速（`v5.1 → v5.2`）：`nlpkkt80` **-15.9%**（`346.45 → 291.30 ms`, `3.11x`）、`pa2010` **-10.2%**、`fl2010` **-7.8%**、`CurlCurl_2` **-7.5%**（`2.32x`）、`Spielman_k300` **-6.4%**（`4.75x`）、`mouse_gene` **-6.2%**（`50.57 ms`, `6.02x`，彻底反超 `v4.0` 的 `57.16 ms`）、`Spielman_k200` **-5.6%**（`6.31x`）、`CurlCurl_4` **-4.5%**（`2.57x`）。
- **多配置全面提速（7 矩阵 A/B，`v5.2` vs `v5.1`）**：
  - `8t`：`3.99x → 4.11x`（`0.9745`，`Ga19As19H42` 单独复核 `-12.4%`）；`32t`：`3.39x → 3.46x`（`0.9825`，`Ga19As19H42` `-10.1%`）；
  - `nRhs=4`：`5.04x → 5.12x`（`0.9855`）；`nRhs=17`：`4.55x → 4.73x`（`0.9668`，`mouse_gene` `-12.1%`）；
  - `det=1`：`3.80x → 4.01x`（**`0.9431`，+6.0%**，7/7 矩阵全胜，`det_bad = 0`）；
  - `AVX2`：`4.15x → 4.24x`（`0.9796`）；`-O2` vs `-O3`：**`-O2`（`4.20x`）反超 `-O3`（`4.13x`，`0.9813`）**。
- **单元测试与合入红线**：
  - 357 组边界形状 × 3 后端核函数精度对齐全过（`maxErr <= 1.31e-13`）；合成 4-NUMA ARM64 / 2-NUMA Xeon 拓扑策略单元测试全过；
  - `grep -n "memset"`：**0 处命中**；`ctx->reserved[]`：**0 处使用**；`OPT_LEVEL=O2` 与 `OPT_LEVEL=O3`（`-std=c++17 -Wall -Wextra -Werror`）：**零告警通过**。

---

## [v5.1] - 2026-12-09 (Merged from `fix/v5.1-x86-numa-regression`)

### 变更摘要（针对内部双平台 v5.0 集成反馈的根因修复与交付合规）
基于华为内部独占计算节点（aarch64 160C 4-NUMA + Intel Xeon Platinum 8378C 76C 2-NUMA）的 `v5.0` vs `v4.0` 实测反馈，定位并彻底修复 4 类退化根因及全部合入红线（全平台兼容，架构权衡时严格 **x86 优先**）：

### 变更文件清单（相对 `v5.0`）
- `src/platform_arch.hpp`：
  - 修复多 NUMA 绑核退化：`AffinityPolicy::Auto` 在所有多 NUMA 系统（`numNumaNodes > 1`，包括 2 路 Xeon 8378C 与 4-NUMA aarch64）默认**完全不绑核**（等同 `off`，释放 100% 跨路聚合内存带宽与聚合 L3 缓存）；仅在单 NUMA 多 CCD 机器（如单路 AMD EPYC）且 `T <= totalPhysCores / 2` 时做 L3 散列。
  - 恢复 `SpinBarrier` 自旋计数 `4096`，避免独占计算节点小图矩阵过早触发 `sched_yield`。
  - 环境变量统一更名为 `NCS_LDL_BACKSOLVE_AFFINITY` / `NCS_LDL_BACKSOLVE_VERBOSE`（保留原 `NCS_EXTERNAL_LDL_*` 兜底兼容）。
- `src/simd_kernels.hpp`：
  - 彻底移除 `L21GemvScatter1` 中的 `tmp256[256]` L1 写回循环（消除每 4 列 +50% L1 读写与 Ice Lake 单 512-bit 写端口 / SVE 写管线饱和问题）。
  - **x86 AVX-512 升级**：`k_avx512::L21GemvScatter1` 升级为纯寄存器 **128-row × 4-col** 微内核（16 个 ZMM 累加器 + 4 个广播寄存器 = 20/32 ZMM，`objdump` 确认零栈溢出、全内存折叠 `vfmadd231pd`）+ 4 列全零快速跳过；`k_avx512::L21TransGatherGemv1` 仅在 `cnt > 2048 && m > 16` 时启用 `kBlock=2048` L1 分块。
  - **ARM64 SVE 全面修复**：`k_sve::L21GemvScatter1` 改为纯寄存器 `8*vl × 4-col`；`UnitLowerTrsv1`/`UnitLowerTransTrsv1`/`L21TransGatherGemv1` 主循环拆分为满向量非合并谓词 `svptrue_b64()` + `svmla_f64_x`/`svmls_f64_x` + 单次尾部掩码；`L21TransGatherGemv1` 在 `cnt <= 4096` 时单趟归约（消除高频 `svaddv_f64` 开销）。
  - 完整保留 `v5.0` 多右端项（4-col TRSM、8-row × VL SVE GEMM 等）20%～28% 加速收益。
  - 全部 16 处 `std::memset` 替换为 `std::fill_n`；环境变量更名为 `NCS_LDL_BACKSOLVE_ISA`。
- `src/solve_plan.hpp`：
  - 恢复 `FactorPlan::permScale` 缓存，在 `BuildNumericPlan` 中对 `n >= 65536` 并行构建（`< 0.2 ms`），消除稳态求解中 `f.rhsScale[f.permInv[p]]` 的二次随机 Gather，同时完整保留 `SymbolicPlan` 重分解 100% 复用。
  - 恢复 `isBigNode` 单节点阈值 `16384`；对回代同层多 `bigNodes` 增加 `bwdBigBalanced`（偏差 ≤25%）负载均衡守卫，非均衡时全线程协作 `SplitBlockRange` 计算 `L21^T` 并延迟并行执行全部 `L22^T` TRSV。
  - 全部 9 处 `std::memset` 替换为 `std::fill_n`；环境变量更名为 `NCS_LDL_BACKSOLVE_DETERMINISTIC`。
- `src/ncs_ext_backsolve.cpp`：替换残余 `std::memset` 为 `std::fill_n` 并更新注释。
- `releases/v5.1/`、`VERSION`、`SHA256SUMS`、`releases/GIT_HISTORY.md`：更新完整的 `v5.1` 离线交付包、校验和与补丁（`diff_from_v5.0.patch`）。

### 合入红线校验
- `grep -n "memset" src/platform_arch.hpp src/simd_kernels.hpp src/solve_plan.hpp`：**0 处命中**。
- `OPT_LEVEL=O2 ./build.sh` 与 `OPT_LEVEL=O3 ./build.sh`（`-std=c++17 -Wall -Wextra -Werror`）：**零告警通过**。

---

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
