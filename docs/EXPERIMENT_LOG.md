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

## v5.1 内部双平台退化根因修复与零 memset 交付（2026-12-09）

### 1. 内部反馈退化根因归因
1. **多 NUMA 强制单节点绑核（最主要退化项）**：分解阶段由未绑核 OpenMP 首次写入，因子数据分散在多 NUMA 节点（x86 2 节点 55%/45%，aarch64 4 节点 23%/34%/14%/29%）。`v5.0` 将 16 线程强制锁在单 NUMA 节点，导致 2 路 Xeon 8378C 聚合内存带宽与 L3 减半（5 大矩阵退化至 1.28x），并引发调用线程与工作池跨 NUMA 自旋屏障抖动（小图退化 15%～84%）。内部 §4.5 已证实不绑核在双平台均最快（aarch64 -18%、x86 -11%）。
2. **`L21GemvScatter1` 中 `tmp256[256]` L1 写回开销**：每 4 列增加 50% L1 读写指令，导致 Ice Lake 单 512-bit 写端口与 SVE 写管线饱和（直接导致 SVE 慢于 NEON 16%）；外加 `k_sve::L21TransGatherGemv1` 在 `512` 步长内高频调用 `svaddv_f64` 及合并谓词 `svmla_f64_m`。
3. **移除 `permScale` 引发稳态二次随机 Gather**：带缩放的稀疏矩阵（如 `ecology1`）每次求解多出 `n` 次随机读取 `rhsScale[permInv[p]]`。
4. **回代非均衡同层多 `bigNodes` 静态分组**：工作量相差数倍的兄弟大超节点均分线程导致严重长尾等待。

### 2. v5.1 修复与 A/B 实测汇总（`master`: AMD EPYC 9T24, 16t）
- **16 矩阵交错 A/B（`v5.1` vs `v4.0`，`16t, nRhs=1`）**：稳态几何平均 `v5.1/v4.0 = 0.999`（`darcy003` 0.798、`boyd2` 0.823、`Ga19As19H42` 0.830、`CurlCurl_2` 0.934、`ca2010` 0.936），**重分解首次求解 `v5.1/v4.0 = 0.814`（快 23%，`2.58x -> 3.16x`）**。
- **空载复核（`load = 0.35 ~ 4.2`）**：`mario002` `0.933x`（首次 `0.689x`）、`ecology1` `0.751x`（首次 `0.708x`）、`Ga19As19H42` `0.979x`（首次 `0.959x`）、`nlpkkt80` `0.950x`（首次 `0.730x`）。
- **多右端项（6 矩阵，`16t`）**：`nRhs=4` 为 `0.410x`、`nRhs=17` 为 `0.396x`；`det=1` 6/6 二进制逐比特一致。
- **合入红线**：核心 3 头文件零 `std::memset`（全部改为 `std::fill_n`）；环境变量统一为 `NCS_LDL_BACKSOLVE_*`；`-std=c++17 -O2/-O3 -Wall -Wextra -Werror` 零告警通过。
- **归档日志与离线交付包**：`logs/v5.1/`、`releases/v5.1/`、`SHA256SUMS`。
---

## v5.2 稠密 TLB 分块、稀疏回代 STLF 消除与 ARM64 4-NUMA 稳定性治理（v5 收尾版，2026-12-10）

### 1. 阶段级 X-ray 剖析与四大瓶颈根因定位
针对内部 `V5.1.md` 反馈（ARM64 160C 4-NUMA 小图 `0.61–1.88x` 抖动、8 线程微弱滞后 `1.07x`、稠密矩阵加速比 `1.06–1.45x` 以及 x86 上 `mouse_gene`/`Spielman_k300` 相对 `v4.0` 残余尾部差距），对 8 只代表矩阵进行了超节点几何特征与阶段级耗时剖析，得出四项关键结论：
1. **稠密前代 `L21` L1 dTLB 抖动（x86 与 ARM64 共有核心瓶颈）**：NCSolver 将超节点宽度限制在 `m <= ~172..426`（`L22` 占比不足 1.5%），但行高 `lda` 高达 `5,715–24,537`（列跨度 `46–196 KB`）。`v5.1` 的行外层 `L21GemvScatter1` 每扫 128 行（AVX-512）或 32 行（SVE `8*vl = 256 B`）就要横跨全部 `m` 列，触发严重 L1 dTLB 驱逐，导致前代 `botFwd/fwdBigL21` 比回代 `L21^T` 慢 **15%–40%**。
   - **方案**：在全 5 后端实现 L1 驻留（`RBLK = 1024`, 8 KB）**列外层 8 列微内核 `L21GemvTileColOuter1`**（`m >= 16 && cnt >= 128`），每个 8 KB 行块仅 1 次 L1 读 + 1 次 L1 写服务 8 次 FMA，并同步应用于 `L21GemvToBuf1`（`det=1`）及加入 `ScatterTmpChunk1` 写预取；ARM64 SVE 下 TLB 查找次数骤降 **32 倍**。
2. **稀疏回代 `L21^T` 的 STLF 停顿与水平归约开销**：大量小超节点（`Spielman_k300` 达 46.1 万个）先标量写入 8 字节 `uBuf[k]` 再立即发起 64/32 字节宽向量读，造成显著 Store-To-Load Forwarding 停顿，使 `botBwd` 比 `botFwd` 慢 47%–75%。
   - **方案**：新增小超节点寄存器直算快路径 `HandleSmallL21TransGather1`、向量宽度匹配的 `uBuf` 融合收集、4 路并行水平归约 `Hsum4x512` / `Hsum4x256` / NEON `vpaddq_f64`，并对 `k_sve` 全部单右端项核手工做 `2*vl`（64 B）展开以优化 GCC 10.3.1 `-O2` 代码生成。
3. **ARM64 4-NUMA 小图抖动（`0.61–1.88x`）与 8 线程滞后**：非 SMT ARM64 服务器上 `asm("yield")` 退化为 1 周期 NOP，`4096` 次自旋仅约 **~3 µs**（对比 x86 `_mm_pause()` 约 ~205 µs），触发高频 `sched_yield()` 风暴并诱发 OS 将线程跨 Socket（距离 35–40）随机迁移。
   - **方案**：`__aarch64__` 切换 `CpuSpinPause()` 至 `isb`（~20–40 周期）并校准自旋阈值（`16384`/`131072`）；读取 `/sys/devices/system/node/node*/distance` 与原生 `SYS_move_pages` 128 页采样，构建 `buildAdaptiveDomainAssignment()`——对均匀 2-NUMA（Xeon 8378C）保持完全不绑核（`-1`），对层次化 4+ NUMA（`maxDist >= 25`）在 `T <= 8` 或小因子（`< 256 MB`）时将线程连续锁定在本 Socket 内，在大因子 `T > 8` 时按页权重连续按 Socket 排布，并将线程私有缓冲移入 `parallelRun` 本地首触。
4. **顶层异构 `bigNodes` 与 `topBuf` 阈值限制**：回代顶层 `2 <= nBig < T` 异构节点改为贪心瓶颈最小化加权团队分配（`bwdUseTeams`，总屏障数由 `2*nBig+1` 降至 `2`）；前代无冲突小节点免原子散射；`topBuf` 256-double 缓存分块归约且 `adaptiveTopBufCap` 上限提升至 `524288`。

### 2. 独占计算节点全量 A/B 验证（`worker02`, AMD EPYC 9T24 32C, Slurm `--exclusive`）
- **原始数据**：`logs/v5.2/ab17_16t_r1_worker02.csv`、`logs/v5.2/ab7_multiconfig_worker02.csv`、`logs/v5.2/ga19_reverify_worker02.csv`。

#### 2.1 17 矩阵交错 A/B（`T=16, nRhs=1, det=0`：`v5.2` vs `v5.1` vs `v4.0`）

| 矩阵 | `v4.0` 稳态 (ms) | `v5.1` 稳态 (ms) | **`v5.2` 稳态 (ms)** | **`v5.2` 加速比** | **`v5.2 / v5.1`** | **`v5.2 / v4.0`** |
|---|---:|---:|---:|---:|---:|---:|
| `ca2010` | 8.32 | 8.43 | **8.26** | 3.48x | 0.979 | 0.993 |
| `fl2010` | 6.43 | 5.71 | **5.26** | 3.56x | **0.922** | **0.818** |
| `mario002` | 5.30 | 5.53 | 5.57 | 2.71x | 1.006 | 1.051 |
| `darcy003` | 5.50 | 5.44 | **5.28** | 2.88x | 0.970 | 0.960 |
| `pa2010` | 4.87 | 6.06 | **5.44** | 3.07x | **0.898** | 1.117 |
| `boyd2` | 7.17 | 8.77 | **8.30** | 2.95x | **0.947** | 1.158 |
| `ecology1` | 12.90 | 12.33 | **12.33** | 4.53x | 1.000 | 0.956 |
| `tx2010` | 14.58 | 12.37 | 12.93 | 3.02x | 1.045 | **0.887** |
| `cond-mat-2005` | 7.18 | 7.51 | **7.24** | 6.42x | 0.964 | 1.008 |
| `mouse_gene` | 57.16 | 53.90 | **50.57** | **6.02x** | **0.938** | **0.885** |
| `Ga19As19H42` | 109.55 | 105.30 | **103.23** | 4.29x | 0.980 | **0.942** |
| `Si41Ge41H72` | 182.21 | 166.62 | **165.72** | 4.36x | 0.995 | **0.909** |
| `CurlCurl_2` | 64.82 | 60.74 | **56.17** | 2.32x | **0.925** | **0.867** |
| `CurlCurl_4` | 312.19 | 254.65 | **243.22** | 2.57x | **0.955** | **0.779** |
| `nlpkkt80` | 309.46 | 346.45 | **291.30** | **3.11x** | **0.841** | **0.941** |
| `Spielman_k200` | 37.87 | 37.88 | **35.78** | **6.31x** | **0.944** | **0.945** |
| `Spielman_k300` | 125.93 | 136.91 | **128.15** | **4.75x** | **0.936** | 1.018 |
| **17 矩阵几何平均** | **3.51x** (首 `2.78x`) | **3.53x** (首 `3.39x`) | **3.71x** (首 **`3.61x`**) | **3.71x** | **0.9545** (首 **`0.9473`**) | **0.9501** (首 **`0.7769`**) |

#### 2.2 多配置全覆盖 A/B（7 矩阵，`v5.2` vs `v5.1`）

| 测试套件 | 线程 / RHS / 模式 | `v5.1` 稳态加速比 | **`v5.2` 稳态加速比** | **稳态耗时比 (`v5.2/v5.1`)** | **重分解首次比** | 确定性错误 |
|---|---|---:|---:|---:|---:|---:|
| `ab7_8t_r1` | `8t, 1-RHS, det=0` | 3.99x | **4.11x** | **0.9745** | **0.9737** | 0 |
| `ab7_32t_r1` | `32t, 1-RHS, det=0` | 3.39x | **3.46x** | **0.9825** | **0.9665** | 0 |
| `ab7_16t_r4` | `16t, 4-RHS, det=0` | 5.04x | **5.12x** | **0.9855** | 0.9968 | 0 |
| `ab7_16t_r17` | `16t, 17-RHS, det=0` | 4.55x | **4.73x** | **0.9668** | **0.9721** | 0 |
| `ab7_16t_det1` | `16t, 1-RHS, det=1` | 3.80x | **4.01x** | **0.9431** (7/7 全胜) | **0.9627** | **0** |
| `ab7_16t_avx2` | `16t, 1-RHS, AVX2` | 4.15x | **4.24x** | **0.9796** | 1.0066 | 0 |
| `ab7_16t_O2` | `16t, 1-RHS, -O2 vs -O3` | `4.13x` (`v5.2 -O3`) | **`4.20x` (`v5.2 -O2`)** | **`0.9813` (`-O2/-O3`)** | **0.9511** | 0 |

- **`Ga19As19H42` 独占复核（排除批测偶发单次脉冲）**：
  - `T=8`：`v5.1 auto = 115.45 ms (4.10x)` → **`v5.2 auto = 101.17 ms (4.61x, -12.4%)`**；
  - `T=16`：`v5.1 auto = 105.54 ms (4.21x)` → **`v5.2 auto = 102.82 ms (4.33x, -2.6%)`**；
  - `T=32`：`v5.1 auto = 131.13 ms (3.36x)` → **`v5.2 auto = 117.92 ms (3.73x, -10.1%)`**。

### 3. 边界精度、拓扑策略单元测试与交付合规
- **核函数边界数值对齐**：覆盖 357 组 `(m, cnt)` 形状 × 3 后端（`avx512` / `avx2` / `scalar`），`maxErr`：`scatter = 3.77e-15`、`toBuf = 7.11e-15`、`trans = 1.31e-13`，全部 `[PASS]`。
- **多 NUMA 拓扑策略单元测试**：合成 4-NUMA ARM64（跨路距离 35–40）、2-NUMA Xeon（距离 20）及页权重连续分配用例，全部 `[PASS]`。
- **合入红线校验**：0 `std::memset`、0 `ctx->reserved[]`、`-std=c++17 -O2/-O3 -Wall -Wextra -Werror` 零告警；`objdump` 确认 `k_avx512::L21GemvTileColOuter1` 零栈溢出；归档离线交付包 `releases/v5.2/` 与标签 `v5.2`。
---

## [v6.0] 2026-12-10 — 单右端项数据流调度创新与回代-迭代精化子树级流水重叠实验日志

### 1. 9 矩阵单右端项 X-ray 深度剖析（架构立项实证）
在 `master` 对 9 只代表矩阵（`ca2010`、`ecology1`、`cond-mat-2005`、`boyd2`、`mouse_gene`、`CurlCurl_2`、`Ga19As19H42`、`Spielman_k300`、`nlpkkt80`）开展 `T=1..32` 分阶段耗时、屏障数、`aboveParent` 占比、分隔定理边审计、SpMV 耗时与 FP32 影子因子数值可行性剖析，确立五大实证规律：
1. **顶树崩塌 vs 底树扩展**：`T=16→32` 时 `botF + botB` 稳定加速 `9%–69%`，但 `topF + topB` 因 **86–1,010 次全局屏障**与 `AtomicSubDouble` CAS 风暴反增 `29%–47%`（`Spielman_k300` 甚至出现无原子 `det=1` 反超 `det=0` 8–16 ms）。
2. **`aboveParent` 占 `87.9%–99.0%`**：在 `topL21` 更新中，落在父节点之上的行占绝对主体（`cond-mat-2005 99.0%`、`Ga19As19H42 98.5%`、`nlpkkt80/mouse_gene 97.1%`、`CurlCurl_2 95.5%`、`boyd2 94.3%`、`Spielman_k300 90.7%`），落在父节点内的行仅 `1%–12%`——直接支撑前代 Priority-Split 与回代 Double-Buffered 前瞻重叠。
3. **消元树分隔定理 9/9 零跨树边**：置换矩阵 $P A P^T$ 中不同底子树间 `crossSubtreeEdges == 0`，底树独自覆盖 `71.5%–98.0%` 的原矩阵非零元（`ecology1 98.0%`、`ca2010 97.0%`、`Spielman_k300 95.7%`、`CurlCurl_2 91.9%`、`nlpkkt80 86.3%`、`boyd2 71.5%`）。
4. **`mouse_gene` 原子 SpMV 风暴**：`ComputeFusedResidualAndBerr` 耗时 `90.53 ms`（达回代本身的 `164.5%`），根因是 `n=45,101` 稠密图触发 2,900 万次 `AtomicAddDouble` CAS 冲突。
5. **数据驱动否决 FP32 影子因子路线**：直接转 FP32 在扰动不定因子上触发大量溢出/下溢（`ca2010` 65 溢出 / 72.9 万下溢、`cond-mat-2005` 32 溢出 / 75.0 万下溢），导致 `ecology1`/`CurlCurl_2`/`Spielman_k300` 残差劣化且转换耗时 100–3500 ms（超过 1–10 次完整求解），因此 `v6.0` 果断放弃该路线。

### 2. 迭代消融与关键微架构发现
- **发现 1（停泊线程必须真休眠，严禁热自旋）**：`v6.0-inc1` 初版让 `tid >= Ttop` 在 `SpinBarrier` 热自旋导致 `Ga19As19H42`/`mouse_gene` 在 `T=16` 劣化 10–20 ms（抢占睿频与核时间片）；升级为 `HybridGate`（1024 次自旋后进入 `cv.wait` 零 CPU 休眠 + ARM64 `seq_cst` Dekker 护栏）并设定 `T <= halfCores` 保持 `Ttop = T` 后彻底消除。
- **发现 2（`T=32` 胖顶树 SMT 同核碰撞与 Roofline L3 域不变量）**：初版 `worker02`/`worker03` 独占基准显示 `T=32` 下薄顶树大涨 `+14%–+36%`，但三大胖顶树（`mouse_gene 82.98ms`、`Ga19As19H42 152.15ms`、`CurlCurl_2 85.39ms`）劣化且首解明显快于稳态。在 `worker01` 执行 `TOP_THREADS × AFFINITY` 消融一锤定音：
  - `mouse_gene T=32`：`v5.2 = 49.43ms` → `v6.0 def = 82.98ms` → **`v6.0 aff=on + Ttop=32 = 47.39ms`**（快于 `T=16`）；
  - `Ga19As19H42 T=32`：`v5.2 = 112.58ms` → `v6.0 def = 152.15ms` → **`v6.0 aff=on + Ttop=32 = 106.17ms`**（`+6.0%`）；
  - `CurlCurl_2 T=32`：`v5.2 = 72.86ms` → `v6.0 def = 85.39ms` → **`v6.0 aff=on + Ttop=32 = 53.60ms`**（`+35.9%`）。
  - **抽象成通用硬件不变量**：单 NUMA 在 `T <= totalPhysCores` 时全物理核跨 L3 域连续排布（避免 `tid == 0` 关键路径与工作线程 SMT 同核碰撞），且 `recommendedTopThreads` 依据 `avgWorkPerLevel = topWork / nTopLevels` 与 `L3_domain / 4` 自动决策（`>= L3/4` 满核跨全 CCD，` < L3/4` 收缩至单 CCD 8 核 + `HybridGate`）。该不变量不改变 2-NUMA Xeon 与 4-NUMA ARM64 既有最优策略。

### 3. 3 节点独占计算节点全量 A/B 验证（`worker01/02/03`, AMD EPYC 9T24 32C, Slurm `--exclusive`）
- **原始归档**：`logs/v6.0/core19_t16_{v52,v60_o3,v60_o2}.csv`、`logs/v6.0/scale9_t{8,16,32}_d{0,1}_{v52,v60}.csv`、`logs/v6.0/mrhs6_t16_n4_{v52,v60}.csv`、`logs/v6.0/isa4_avx2_t16_{v52,v60}.csv`、`logs/v6.0/ir10_ab.csv`。
- **纯回代总结**：
  - `CORE-19 T=16 det=0`：`v5.2 = 3.768x` → **`v6.0 (-O3) = 3.850x`**（**`+2.25%`**, `10W/6T/3L`：`Cube_Coup_dt6 +21.1%`、`nlpkkt80 +17.2%`、`boyd2 +16.2%`、`Spielman_k300 +9.3%`、`Long_Coup_dt0 +7.0%`）；`-O2 = 3.727x`。
  - `SCALE-9 T=8 det=0`：`3.879x → 4.036x`（**`+3.83%`**, `4W/4T/1L`）。
  - `SCALE-9 T=32 det=0`：`3.226x → 3.621x`（**`+12.30%`**, `7W/0T/2L`, `refac1 +11.6%`）。
  - `SCALE-9 T=32 det=1`（9/9 位级对齐）：`2.821x → 3.347x`（**`+18.91%`**, `7W/1T/1L`, `refac1 +12.9%`）。
  - `AVX2-4 T=16`：`3.117x → 3.177x`（**`+1.86%`**, `2W/2T/0L` 零回退）；`MRHS-6 nRhs=4`：`4.986x → 4.935x`（保持稳健）。
- **统一求解 + 迭代精化总结（10 矩阵 `steps=2`，`NatIR` vs `v5.2 IR` vs `v6.0 Pipelined IR`）**：
  - `T=8  det=0`：**`5.225x`** vs NatIR / **`1.234x (+23.41%)`** vs `v5.2 IR`；
  - `T=16 det=0`：**`5.690x`** vs NatIR / **`1.234x (+23.40%)`** vs `v5.2 IR`（**10/10 全胜**）；
  - `T=16 det=1`（10/10 位级对齐）：**`5.859x`** vs NatIR / **`1.497x (+49.68%)`** vs `v5.2 IR`（**10/10 全胜**）；
  - `T=32 det=0`：**`5.968x`** vs NatIR / **`1.754x (+75.44%)`** vs `v5.2 IR`（**10/10 全胜**）；
  - `T=32 det=1`（10/10 位级对齐）：**`5.254x`** vs NatIR / **`1.994x (+99.41%)`** vs `v5.2 IR`（**10/10 全胜**）。
- **测试与合规**：`tests/test_v6_unit_ir.cpp` 在 `auto`/`avx2`/`scalar` 下全部 0 失败（含 9 矩阵步1/2 强制发散位级回滚、`ctx->hasMatrix` 3.7.3 钩子）；0 `memset`、0 `ctx->reserved[]`、`-std=c++17 -O2/-O3 -Wall -Wextra -Werror` 零告警；全部计算节点 `worker01/02/03` 已确认关停（`drained`）。

---

## [v6.1] 2026-12-11 — 响应内部实测反馈（GitHub Issue #1）冷路径、稠密内核与满核调度精修实验日志

### 1. Issue #1 根因复现与分阶段剖析
按照 NCSolver 内部 76 核 2-NUMA Xeon 测试协议（`METIS` + `deterministicParallel=true` + 重分解单次冷解 `refac1`），对全部退化点开展分阶段剖析：
1. **`BuildNumericPlan` 冷路径占比惊人**：`plan->permScale.resize(f.n)` 每次重分解触发单线程 `mmap` + C++ 零初始化（`boyd1 2.03ms` vs 回代 `0.38ms`；`Spielman_k300 31.8ms`；`Spielman_k500 165.3ms`；`Spielman_k600 ~330ms`），叠加 `numSwapPairs==0`/`num2x2==0` 时无效分配扫描 `swapOff`/`p2x2Off`，以及 `wDiv = min(T, 20)` 引起的 32t 底树不均衡（`1.28x`）。
2. **`cond-mat-2005` 顶树 81.3% 屏障风暴**：`maxM=40, topLv=213, bigLv=184, dagChains=1`，`mp >= 48` 阻塞了全部 184 个大节点重叠，叠加 `dagChains=1` 无效 DAG 开销与 2-NUMA 跨槽 UPI 同步抖动。
3. **32t 稠密大因子 `tid==0` 过载与 `fwdUseRowPart` 碎片化**：无守卫的 `fwdOverlapNext`/`bwdLookaheadNext` 在 `Cube_Coup_dt6`（25/26 层关键路径 +35%）与 `nlpkkt80`（22/23 层 +30%）上使 `tid==0` 单核过载。

### 2. 第一轮独占节点验证暴露的 `T=32` 隐藏缺陷与根治
首轮 24 矩阵独占节点复测中，`T=8`（`v6.1/v5.2 = 0.8504`）与 `T=16`（`0.8109`）已大幅领先，但 `T=32` 暴露出三处从 `v6.0` 延续至今的深层缺陷，经隔离诊断全部实证根治：
1. **单 NUMA 满核（`T == totalPhysCores = 32`）9-on-8 CCD 碰撞**：`PersistentSpinPool` 仅绑工作线程 `1..31` 未迁移主线程 `tid==0`，导致某 CCD 9 线程争抢 8 物理核及首次 `pthread_setaffinity_np` 迁移毛刺。恢复单 NUMA `T >= totalPhysCores → -1` 后立竿见影：`Si41Ge41H72 193.8→180.6ms`、`Long_Coup_dt0 613.2→570.0ms`、`boyd1 7.54→0.19ms`、`cond-mat-2005` 首解 `82.28→5.50ms`；而 `T=8/16` 完整保留 4-CCD 带宽摊平。
2. **Roofline `bwThreshold` 误限流与极小顶树 `HybridGate` 唤醒风暴**：`L3/4`（8.4MB/层）误将 `mouse_gene`（6.0MB/层, 190M）限流至 8/16 核（`86ms/54ms` vs 满核 `33–37ms`），而 `boyd1`（`topWork=16K`）/`boyd2`（`607`）触发 `HybridGate` 短自旋（`1024` 次 ≈ 4us）导致 24 线程 futex 唤醒风暴。将 `bwThreshold` 校准为 `clamp(L3/16, 200K, 328K)`、单 NUMA `nBigLevels>=16` 保满核、`topWork<64K` 免 `HybridGate`、`waitParked` 自旋增至 `16384` 次，并收紧 `bwdUseDyn` 均衡上限至 `maxW <= 1.5 * avgThreadW`。

### 3. 第二轮最终独占节点全量验证（`worker02` + `worker03`, Slurm `--exclusive`, `logs/v6.1/`）
- **24 矩阵 METIS `det=1`（`refac1` 冷重分解首解口径，72/72 位级对齐 `det_exact=1`）**：
  - `T=8`：`v6.1/v5.2 = 0.8472`（**13 胜 / 11 平 / 0 负**）、`v6.1/v6.0 = 0.8706`、对 Native32 `4.51x`（`v5.2` `3.82x`）；稳态 `0.9607`。
  - `T=16`：`v6.1/v5.2 = 0.7168`（**19 胜 / 4 平 / 1 负**）、`v6.1/v6.0 = 0.6474`、对 Native32 `5.97x`（`v5.2` `4.28x`）；稳态 `0.8864`。
  - `T=32`：`v6.1/v5.2 = 0.8181`（**14 胜 / 4 平 / 6 负**）、`v6.1/v6.0 = 0.6752`、对 Native32 `6.23x`（`v5.2` `5.10x` / `v6.0` `4.21x`）；稳态 `0.9901`（对 `v6.0` `0.8704`）。
  - 代表逆转：`Spielman_k600`（8t `0.474x` / 16t `0.316x` / 32t `0.267x`）、`cond-mat-2005`（8t `0.789x` / 16t `0.137x` / 32t `0.947x`）、`boyd1`（8t `0.784x` / 16t `0.564x` / 32t `0.238x` vs v6.0）、`mouse_gene` 32t `86.29→37.27ms`、`nlpkkt120` 32t 稳态 `1325.68→1222.88ms`（`-103ms`）、`Cube_Coup_dt0/dt6` 32t 稳态 `0.926x/0.913x` vs v6.0。
- **6 矩阵 SCOTCH 回归（36/36 `det_exact=1`）**：`det=0` `T=8/16/32` 稳态 `0.979/0.977/0.955`；`det=1` `T=8/16/32` 稳态 `1.010/0.976/0.956`。
- **合规与清理**：`tests/test_v6_unit_ir.cpp` 全 3 ISA（`auto`/`avx2`/`scalar`）`fails=0`；`-O2`/`-O3 -Wall -Wextra -Werror` 零告警；0 `memset`、0 `reserved[]`；全部计算节点（`worker02`/`worker03`）已确认关机（`drained`），临时 `/data/shared/lx_v61_bench` 已清空。
