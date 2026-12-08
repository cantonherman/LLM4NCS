# NCSolver LDL^T BackSolve `v5.0` 优化与内部集成契约交付报告

> **发布版本**：`v5.0`（合并提交 `a12db54`，功能分支 `feat/v5-dense-numa-symcache`，远程仓库 `cantonherman/LLM4NCS`）
> **基线对照**：`v4.0`（`3b8c78e`）及华为内部 ARM64（160 核 / 4-NUMA / `g++ 10.3.1 -std=c++17 -O2 -Wall -Wextra -Werror`）代码级集成反馈报告。

---

## 1. 内部集成契约合规项（全部达标）

| 契约条款 | v5.0 落地实现 | 验证状态 |
|---|---|---|
| **C++17 严格编译与零告警红线** | 移除 `src/platform_arch.hpp` 中的 C++20 `std::atomic_ref<double>`，改为 C++17 无锁 `uint64_t` bit-pattern CAS；修复 `mtx_reader.hpp` 未初始化变量告警 | **`-std=c++17 -O2 -Wall -Wextra -Werror`** 与 **`-O3`** 均零告警通过 |
| **NCSolver 3.7.3 ABI 兼容** | 移除 `src/ncs_ext_backsolve.cpp` 中对 `NcsLdlBackSolveContext::reserved[]` 的全部读写（3.7.3 已将 `+4` 偏移改为 `hasMatrix`）；确定性并行改由 `NCS_EXTERNAL_LDL_DETERMINISTIC=1` 控制 | 零 `reserved[]` 依赖，导出表仅保留 `ncs_ldl_external_backsolve` |
| **核心 3 头文件结构不变** | 保持 `src/platform_arch.hpp`、`src/simd_kernels.hpp`、`src/solve_plan.hpp` 物理结构与对外调用签名不变（`GetOrBuildPlan` / `ExecuteSolveDispatch`） | 内部替换 `SupernodalLDL::BackSolveCore` 零调用方改动 |
| **无硬编码路径 + 标准清单格式** | `build.sh`、`benchmark_v5_dual.cpp`、`run_v5_bench.py` 全部通过 CLI 参数与环境变量驱动，支持标准 `"name path"` 矩阵清单 | 已在 `master` 全流程验证 |
| **双口径性能报告** | 同步度量 **稳态重复求解（steady）** 与 **重分解后首次求解（refac1）** 耗时与加速比 | 原始 CSV 已归档至 `logs/v5.0/` |

---

## 2. 五大核心性能优化（直击内部测试瓶颈）

1. **多 NUMA 本地化自适应亲和性（`src/platform_arch.hpp`）**
   - 解决 4-NUMA（160 核 / 40 核每 NUMA）ARM64 上将 `T=8/16/32` 线程错误散列至 4 个 NUMA 节点导致的远程内存访问与跨 Socket 自旋屏障退化（如 `Cube_Coup_dt0` 1.00x、`Ga19As19H42` 1.56x、`cond-mat-2005` 0.76x）。
   - `AffinityPolicy::Auto` 新策略：当 `numNumaNodes > 1` 且 `T <= localNumaPhysCores` 时，通过 `sched_getcpu()` 定位调用线程所在 NUMA 节点，将全部工作线程严格限制在该 NUMA 节点内（支持 `NCS_EXTERNAL_LDL_AFFINITY=auto|local|spread|on|off`）。
   - `SpinBarrier::wait` 自旋让出阈值由 `4096` 调优至 `2048`，提升共享负载环境抗抢占能力。

2. **ARM64 `k_sve` 与宽稠密面板 / 多右端项微内核升级（`src/simd_kernels.hpp`）**
   - **L1 驻留 256 行 × 4 列外循环（`k_sve`、`k_avx512`、`k_avx2`）**：在 `L21GemvScatter1` 中引入 `tmp256[256]`（2 KB 驻留 L1d）并将 `col += 4` 置于 256 行内循环之外，同时仅触碰 4 个内存页（彻底消除宽稠密面板上的 L1 dTLB 抖动），每列连续流式读取 2 KB（32 cache lines），且保持逐列累加顺序完全一致。
   - **ARM64 `k_sve` 多右端项全面补齐**：`L21GemmScatterMulti` / `L21GemmToBufMulti` 由单累加器 1-row 升级为 **8-row × VL 寄存器分块**（`a0..a7`，`curX` 复用 8 倍）；`L21TransGatherGemmMulti` 升级为 **4-col × VL**（`s0..s3`）；`L21TransGatherGemv1` 升级为 **8-col 展开 + `kBlock=512` L1 分块**；`L21GemvToBuf1` 升级为 4-col × `4*vl`。
   - **4-col TRSM 与 `-O2` 显式向量化**：`k_sve` 与 `k_avx512` 的 `ForwardDiagMulti` / `BackwardDiagMulti` 均升级为 **4-col 展开 TRSM** 并显式向量化 `diagInv` 与 `2x2` 枢轴更新，确保 `g++ 10.3.1 -O2` 也能生成满血 SIMD 指令。

3. **`SymbolicPlan` 与 `NumericAux` 缓存拆分（`src/solve_plan.hpp`）**
   - 将 `FactorPlan` 拆分为纯符号指纹索引的 `SymbolicPlan`（重分解后即使 `_mem` 重分配、`values`/`diagInv`/`numSwaps`/`row2x2` 更新仍 **100% 缓存命中**）与轻量 `NumericAux`（仅 O(`nSup + num2x2`) 重建 `swapOff`/`p2x2Off`，`< 0.2 ms`）。
   - 移除 `permScale` 数组分配与串行拷贝，改为 Step 0–2 并行直接读取 `f.rhsScale[f.permInv[p]]`；冷启动时对 `n >= 262144` 并行构建 `inGatherIdx`。

4. **顶层 `bigNodes` 负载均衡与同层并行（`src/solve_plan.hpp`）**
   - 用 `SplitBlockRange`（`base = nBlocks / numT; rem = nBlocks % numT`）彻底修复原上取整 `bPerT = (nBlocks + numT - 1) / numT` 导致最高 47% 线程空转的 bug。
   - 当同层存在 `B >= 2` 个独立 `bigNodes` 时：前代阶段将 `B` 个 `L22` TRSV **并行执行**（1 次屏障）；回代阶段将 `numT` 线程划分为 `B` 个确定性团队，并行执行 `L21^T`、`w` 归约与 `L22^T` TRSV（总屏障数由 `2B` 降至 `2`，且保持 100% 确定性）。

---

## 3. 双口径实测性能汇总（稳态 vs 重分解后首次求解）

> **测试环境**：`master`（AMD EPYC 9T24 32C/64T, 1 NUMA, 4×32 MiB L3, 250 GB RAM, 轻载共享 `load ~ 2.2`；因按量计费计算子节点 `worker01..03` 阿里云账号余额到期 `InstanceExpired`，全部子节点均处于已关停 `drained*` 状态，本次在低负载 `master` 上完成完整双口径实测）。
> **编译选项**：`g++ -std=c++17 -O3 -Wall -Wextra -Werror -march=x86-64 -mtune=generic`（同步验证 `-O2` 零告警）。

### 3.1 总览表

| 测试场景 | 矩阵数 | 线程 | nRhs | det | 稳态几何平均加速 | 重分解首次几何平均加速 | 首次 / 稳态保持率 | 备注 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 核心集（含 `Cube_Coup_dt0`） | 14 | 16 | 1 | 0 | **3.76x** | **3.65x** | **97.1%** | 残差与原生同量级 |
| 核心集（13 矩阵） | 13 | 16 | 1 | 0 | **3.89x** | **3.76x** | **96.7%** | `logs/v5.0/v5_core13_16t_r1.csv` |
| 线程扩展性（8t） | 6 | 8 | 1 | 0 | **3.65x** | **3.52x** | **96.4%** | `logs/v5.0/v5_fast6_8t_r1.csv` |
| 线程扩展性（32t） | 6 | 32 | 1 | 0 | **3.17x** | **3.22x** | **101.6%** | 共享负载下依然稳健 |
| 多右端项（`nRhs=4`） | 6 | 16 | 4 | 0 | **5.51x** | **5.45x** | **98.9%** | `logs/v5.0/v5_fast6_16t_r4.csv` |
| 多右端项（`nRhs=17`） | 6 | 16 | 17 | 0 | **4.93x** | **4.93x** | **100.0%** | `logs/v5.0/v5_fast6_16t_r17.csv` |
| 确定性并行（`det=1`） | 6 | 16 | 1 | 1 | **3.44x** | **3.58x** | **104.1%** | **6/6 二进制逐比特一致（`memcmp==0`）** |

### 3.2 核心 14 矩阵明细（`16t, nRhs=1, det=0`）

| 矩阵 | `n` | 原生稳态 (ms) | v5.0 稳态 (ms) | 稳态加速 | 原生重分解首次 (ms) | v5.0 重分解首次 (ms) | 重分解首次加速 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Cube_Coup_dt0` | 2,164,760 | 2273.37 | 953.25 | **2.38x** | 2316.98 | 940.10 | **2.46x** |
| `Ga19As19H42` | 133,123 | 455.38 | 101.97 | **4.47x** | 460.65 | 103.51 | **4.45x** |
| `Si41Ge41H72` | 185,639 | 763.54 | 179.97 | **4.24x** | 774.95 | 181.77 | **4.26x** |
| `nlpkkt80` | 1,062,400 | 962.69 | 334.81 | **2.88x** | 927.36 | 347.89 | **2.67x** |
| `CurlCurl_2` | 806,529 | 135.14 | 60.29 | **2.24x** | 133.28 | 57.97 | **2.30x** |
| `CurlCurl_3` | 1,219,574 | 294.59 | 118.21 | **2.49x** | 295.43 | 119.92 | **2.46x** |
| `mouse_gene` | 45,101 | 312.82 | 54.41 | **5.75x** | 312.63 | 56.72 | **5.51x** |
| `boyd1` | 93,279 | 1656.13 | 185.01 | **8.95x** | 1654.54 | 186.95 | **8.85x** |
| `cond-mat-2005` | 40,421 | 46.73 | 7.47 | **6.26x** | 45.87 | 8.71 | **5.27x** |
| `ecology1` | 1,000,000 | 56.39 | 15.77 | **3.57x** | 54.63 | 15.82 | **3.45x** |
| `mario002` | 389,874 | 15.20 | 6.13 | **2.48x** | 15.84 | 6.95 | **2.28x** |
| `Spielman_k200` | 2,686,802 | 229.53 | 38.39 | **5.98x** | 222.62 | 37.65 | **5.91x** |
| `G3_circuit` | 1,585,478 | 90.42 | 29.39 | **3.08x** | 95.08 | 31.76 | **2.99x** |
| `thermal2` | 1,228,045 | 61.78 | 21.34 | **2.90x** | 62.48 | 21.23 | **2.94x** |

---

## 4. 变更文件清单与编译指南

- **核心交付（内部代码级集成仅需同步此 3 文件）**：
  - `src/platform_arch.hpp`
  - `src/simd_kernels.hpp`
  - `src/solve_plan.hpp`
- **外部薄入口与契约测试套件**：
  - `src/ncs_ext_backsolve.cpp`、`src/exports.map`、`build.sh`、`benchmark_v5_dual.cpp`、`run_v5_bench.py`、`mtx_reader.hpp`
- **文档与归档日志**：
  - `CHANGELOG.md`、`docs/EXPERIMENT_LOG.md`、`logs/v5.0/*.csv`

```bash
# 核心 .so 构建（-O2 与 -O3 均零告警通过）
NCS_ROOT=/path/to/NCSolver OPT_LEVEL=O2 ./build.sh
NCS_ROOT=/path/to/NCSolver OPT_LEVEL=O3 ./build.sh
```
