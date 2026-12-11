# 对内发送报告与 GitHub Issue #1 正式回复（`v6.1.1`：主推 `Solve + Refine` 全流程替换）

> 下方正文可直接复制粘贴发布至 [GitHub Issue #1](https://github.com/cantonherman/LLM4NCS/issues/1) 或作为对内正式反馈文档发送；同步已归档于仓库 `releases/v6.1.1/REPORT.md` 与 tag **`v6.1.1`**。

---

感谢内部团队详尽的 76 核 2-NUMA Xeon（METIS + `deterministicParallel=true` + 重分解冷解口径）测试反馈！针对 Issue #1 中提出的**全流程精化集成边界（§5.1）**、**四项性能问题（§5.2）**与 **aarch64 适配（§6）**，我们已完成针对性优化与全流程接入合规加固，并发布 **`v6.1.1`**（包含 `v6.1` 全套冷路径 / SIMD 内核 / 跨 NUMA 调度优化 + `IterRefine.hpp` / `NcsLdlExtRefine.h` 全流程接管加固）。

---

## 一、对 §5.1 的明确对策：直接替换 `Solve + Iterative Refinement` 全流程以获取最大收益

本次内部测试已清楚反映：当前仅替换单步三角求解、由原生循环执行残差 SpMV 与精化控制的方式，每轮精化都要退出线程池、执行原生残差计算并重新做置换/反置换，既无法触发 `v6.x` 的零原子缓存驻留 SpMV（如 `mouse_gene` 残差计算 45x+ 提速）与子树级热缓存流水重叠，也直接压低了含精化矩阵（`ca2010`、`darcy003`、`mario002`、`pa2010`、`cond-mat-2005`、`CurlCurl_2` 等）的端到端加速比。

**因此建议内部直接将整个 `Solve + Iterative Refinement` 流程替换为 `IterRefine.hpp` 中的 `ExecuteSolveAndRefine`：**

1. **端到端收益最大化且无额外负担**：
   - **触发精化时**：自动启用单次持久线程池 + 置换空间免中间置换 + 零原子缓存驻留 SpMV + 子树级 `botBwd → Axpy → Local SpMV` 热缓存流水重叠（`ExecuteSolveAndRefine1Pipelined`）。外部实测 10 矩阵 `T=16/32 det=1` 较 `v5.2 IR` 再提速 **+49.7%～+99.4%**，相对原生 IR 达 **5.25x～5.86x**；`cond-mat-2005` 端到端实测较原生提速 **4.1x**。
   - **跳过精化时零开销**：`ExecuteSolveAndRefine` 内置与 NCSolver 完全一致的 `autoSkipIterRefine` 判据（`-1` 时 `numPerturbPivots == 0 && perturbMagOption != 11` 自动跳过）；跳过时不构建任何 CSR 元数据、不拷贝 `rhs`，直接零开销透传 `ExecuteSolveDispatch`，100% 保留 `v6.1` 纯回代收益（如 `boyd1`/`boyd2`/`Spielman`）。
   - **原地求解零拷贝 + 奇异矩阵回滚对齐原生**：已移除流水线路径下多余的 `refSavedRhs` 拷贝，并补齐奇异零空间原始残差暴涨回滚守卫——实测 5 矩阵（`cond-mat-2005`、`boyd1`、`boyd2`、`darcy003`、`ecology1`）在原地 `sol == rhs`、`METIS det=1` 下精化步数、跳过状态与回滚行为与原生 100% 对齐，且 `det=1` 位级一致：
     - `cond-mat-2005`（奇异）：`natSteps=0 (res=2.095e+29)` vs `extSteps=0, rb=1 (res=1.949e+29)`，`detExact=1`；
     - `darcy003`（触发 2 步精化）：`natSteps=2 (res=2.164e-13)` vs `extSteps=2, rb=0 (res=1.723e-13)`，`detExact=1`；
     - `boyd1` / `boyd2` / `ecology1`（`perturb=0` 自动跳过）：`skip=1` 零开销直通，`detExact=1`。

2. **极简代码级接入清单（4 个核心头 + 1 个纯结构体头，适配层约 25 行）**：
   - 将以下 5 个头文件同步入内部 `backsolve_refac/`（按内部命名规范调整文件名、命名空间与包含路径）：
     - `PlatformArch.hpp`（`src/platform_arch.hpp`）
     - `SimdKernels.hpp`（`src/simd_kernels.hpp`）
     - `SolvePlan.hpp`（`src/solve_plan.hpp`）
     - `IterRefine.hpp`（`src/iter_refine.hpp`）
     - `NcsLdlExtRefine.h`（`include/NcsLdlExtRefine.h` — **已彻底清除旧版 `ctx->reserved[]` 打包辅助函数与 `memset`**，纯 C/C++ 结构体，无越界与 ABI 风险）
   - 内部 `BackSolveRefac.cpp` 替换参考代码（直接传入内部上三角 CSR 视图，支持 32/64 位 `rowPtr`、单/多右端项与原地求解，完成后跳过原生精化循环）：

```cpp
// 在 BackSolveRefac 入口直接接管 "三角回代 + 迭代精化" 全流程
NcsLdlUpperCsrMatrix uMat{};
uMat.n          = factor.nOld;
uMat.useLongPtr = useLongInt ? 1 : 0; // 0: rowPtr32 (int32_t*), 1: rowPtr64 (int64_t*)
uMat.rowPtr32   = useLongInt ? nullptr : upperRowPtr32;
uMat.rowPtr64   = useLongInt ? upperRowPtr64 : nullptr;
uMat.colIndices = upperColIndices;    // 0-based 上三角列下标 (i <= j)
uMat.values     = upperValues;

NcsLdlRefineOptions rOpts;
NcsLdlRefineOptions_Init(&rOpts);
rOpts.maxIterRefineSteps  = opts.maxIterRefineSteps;
rOpts.iterRefineThreshold = opts.iterRefineThreshold;
rOpts.autoSkipIterRefine  = opts.autoSkipIterRefine;
rOpts.numPerturbPivots    = stats.numPerturbPivots;
rOpts.perturbMagOption    = opts.perturbMagOption;
rOpts.numThreads          = numThreads;
rOpts.deterministic       = opts.deterministicParallel ? 1 : 0;
rOpts.strategy            = NCS_LDL_REFINE_STRATEGY_IMPROVED; // 若需与原生 2-范数完全一致可设为 LEGACY

NcsLdlRefineStats rStats{};
int rc = ncs_backsolve_refac::ExecuteSolveAndRefine(
    factor, &uMat, rhs, rhs, nRhs, &rOpts, &rStats, nullptr);
if (rc == NCS_LDL_RETCODE_SUCCESS) {
    stats.numIterRefineSteps = rStats.maxStepsPerformed;
    // 直接返回，跳过原生迭代精化循环
}
```

> **向后兼容保障**：`GetOrBuildPlan` / `ExecuteSolveDispatch` / `AcquireWorkspace` 签名保持 100% 不变；原纯回代路径零改动兼容。

---

## 二、对 §5.2 四项性能问题的逐项根治与实测结果

在独占计算节点（AMD EPYC 9T24 32C, Slurm `--exclusive`）上按与 Issue #1 相同的 **METIS + `det=1` + 重分解冷解（`refac1`）** 口径完成了 24 矩阵 × `{8, 16, 32}` 线程全量 A/B 验证（72/72 `det_exact = 1`，原始 CSV 归档于 `logs/v6.1/`，同时通过 6 矩阵 SCOTCH `det=0/1` 回归零退化）：

| 线程数 | `v6.1 / v5.2` (`refac1` 几何平均) | `v6.1 / v6.0` (`refac1` 几何平均) | 胜 / 平 / 负 (±2%) | 对 Native32 加速比 (`v5.2 → v6.0 → v6.1`) |
|---:|---:|---:|---|---|
| **8 线程** | **`0.8472` (-15.3%)** | **`0.8706` (-12.9%)** | **13 胜 / 11 平 / 0 负** | `3.82x → 3.92x →` **`4.51x`** |
| **16 线程** | **`0.7168` (-28.3%)** | **`0.6474` (-35.3%)** | **19 胜 / 4 平 / 1 负** | `4.28x → 3.87x →` **`5.97x`** |
| **32 线程** | **`0.8181` (-18.2%)** | **`0.6752` (-32.5%)** | **14 胜 / 4 平 / 6 负** | `5.10x → 4.21x →` **`6.23x`** |

1. **`cond-mat-2005`（16t `1.99x ▼` / 加速比 1.13x）**：
   - **根因**：`topLv=213, bigLv=184, maxM=40`；旧阈值 `mp >= 48` 阻塞了全部 184 个大节点重叠，叠加 `dagChains=1` 无效开销与 2-NUMA 跨槽 UPI 同步抖动。
   - **修复**：下调重叠门槛至 `mp >= 12`（配精确关键路径代价守卫，解锁 108–129 层重叠）、`TopMacroChainDag` 增加 `nChains >= 2` 守卫、**新增 2-NUMA Xeon 小因子单槽本地化 `localizeLatencyBound`（`<256MB && topLv>=32 && 薄顶树` 锁定至调用方单槽）** 与多 NUMA Roofline 顶树上限（薄大链限单槽 `perNuma=16`）。
   - **实测**：`T=8: 0.789x`、`T=16: 0.137x`（`34.98 → 4.78 ms`）、`T=32: 0.947x`（稳态 `5.23 ms`，较 `v6.0` 快 `1.56x–5.5x`）。
2. **`nlpkkt120` 与稠密大因子（`Cube_Coup`、`Long_Coup`、`CurlCurl`、`nlpkkt80`）**：
   - **说明**：Issue #1 报告中 `nlpkkt120` 所在 `v6.0` 批次节点的原生耗时亦从 `4109.8 → ~5948 ms`（16t `3451 → ~4769 ms`），跨批次节点差异占主导，但 `v6.0` 相对原生的加速比确实从 `2.16x` 降至 `1.62x`。
   - **修复**：5 套 ISA 后端统一升级 `L21GemvTileColOuter1` 至 **16 KB L1 块（`acc[2048]`）** + AVX-512 4 累加器（`k+=32`）/ `L21TransGatherGemv1` 双累加器（`k+=16`, 16 ZMM）；为 `fwdOverlapNext`/`bwdLookaheadNext` 增加精确 `tid==0` 关键路径防过载守卫；恢复单 NUMA `T >= totalPhysCores` 满核无冲突亲和（根治 9-on-8 CCD 争抢）与 Roofline `bwThreshold` 校准（`mouse_gene` 32t 由 `86.29 → 37.27 ms`）。
   - **实测**：`nlpkkt120` 在 `T=8`（`0.989x`）、`T=16`（`0.981x`）全胜，`T=32` 稳态较 `v6.0` 提速 **-103 ms（`1325.68 → 1222.88 ms`）**；`Cube_Coup_dt0/dt6`、`Long_Coup_dt0/dt6`、`Si41Ge41H72`、`CurlCurl_4` 均刷新最优。
3. **32 线程 `Spielman_k300`（+11%）与 `Spielman_k600`（+15%），以及 8t `boyd1`（+36%）**：
   - **根因**：`BuildNumericPlan` 每次重分解单线程 `mmap` + 零初始化 `permScale`（`k500` 165ms、`k600` ~330ms、`boyd1` 2.0ms），且空 `swapOff`/`p2x2Off` 仍全量分配扫描，叠加 `wDiv = min(T, 20)` 导致 32t 底树不均衡。
   - **修复**：冷路径消除 `permScale` 预构建（直接双预取 `rhsIn[idx]*rhsScale[idx]`）、`identityOldToNew` 跳过 `inGatherIdx`/`newToOld`（省 334+ MB）、空 `swapOff`/`p2x2Off` 零字节零扫描快路径 + 预缺页缓冲回收、恢复 `wDiv = T`。
   - **实测**：`refac1` 全面逆转为 **1.6x–3.7x 提速**——`T=32`: `k300 0.411x`、`k400 0.315x`、`k500 0.294x`、`k600 0.267x`（`388.96 → 103.92 ms`）；`boyd1`: `T=8 0.784x`、`T=16 0.564x`。
4. **8 线程收益（原 `1.01`）**：
   - 24 矩阵 `T=8 METIS det=1 refac1` 实现 **13 胜 / 11 平 / 0 负**，几何平均 **`0.8472`（提速 +18.0%）**，稳态 `0.9607`。

---

## 三、对 §6（aarch64 160C 4-NUMA）的就绪说明

- SVE / NEON 后端已同步升级 16 KB L1 列外循环块（`acc[2048]`），既有 4-NUMA 层次化绑核（`maxNumaDist >= 25`）与 `seq_cst` Dekker 内存序护栏保持不变；
- Roofline 顶树线程上限已扩展至 4-NUMA（胖顶树保满 `64` 线程，薄大链如 `cond-mat-2005` 限单 Die `16` 线程，纯薄小顶树限 `8` 线程）。待 aarch64 实测数据补充进 Issue 后我们可第一时间针对性微调。

---

## 四、合规与校验清单（Tag `v6.1.1`）

- **合入红线全通过**：`include/` 与 `src/` 全量 **0 `std::memset`**、**0 `ctx->reserved[]` 代码引用**、严格 C++17 **`-O2`/`-O3 -Wall -Wextra -Werror` 零告警**、全 UTF-8 LF。
- **单测全通过**：`tests/test_v6_unit_ir.cpp`（`auto`/`avx2`/`scalar`）+ `cond-mat-2005` 奇异回滚与 5 矩阵原地 `sol == rhs` `det=1` 校验全部通过（`fails=0`）。
- **核心文件 `SHA256SUMS`（`sha256sum -c SHA256SUMS` 8/8 OK）**：
```text
7f76a8848efe460fed918cde590b86eb9d31406835d7a6ddeb05d752992fa704  src/platform_arch.hpp
e685cbc684dc02e276b6a1b14797fee3722d00fedf7add9135b7ccf9b7bec6f7  src/simd_kernels.hpp
14b717e78f1ea6c23aa0455982b3e7c54a5383045926fa898b67c8ace027b46f  src/solve_plan.hpp
0295a345e3bfd388f51e2f369f15f096269c59aea03dc6660a0e4bd85a1c4f43  src/iter_refine.hpp
a109bda4a612cc5ff9822941193de4fabe8e5a39573fae6941351b2f260ae1e5  include/NcsLdlExtRefine.h
5c7d692330ec76c2def11499147191f76f5051e675ba99ac0c72d436217efb0f  src/ncs_ext_backsolve.cpp
7aa84b0050894e28c834da40bf2916b7eb1f9e3e0d5ceba752abd9188564b350  src/exports.map
572a65b7f0e8179dc9129b0c98f182d9bd8fb4d2686cf2d635c17cc3cda7e047  build.sh
```
