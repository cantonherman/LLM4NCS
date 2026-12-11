# Changelog — NCS External LDL BackSolve & Iterative Refinement Module

## [v6.1.1] - 2026-12-11 (Full-Pipeline Solve+IR Internal Integration Hardening)

### 变更摘要（面向内部直接替换 `Solve + Refine` 全流程的 ABI 清理与奇异回滚加固）
- `include/NcsLdlExtRefine.h`：彻底移除旧版 `NcsLdlPackRefineContext` / `NcsLdlUnpackRefineContext` / `NcsLdlRefineContextExt`（消除对 NCSolver 3.7.3 `ctx->reserved[3]` 的越界隐患与 `reserved[]` 引用），将 `NcsLdlRefineOptions_Init` 改为纯字段初始化，实现 `include/` + `src/` 全量 **0 `memset`、0 `reserved` 代码引用**。
- `src/iter_refine.hpp`：
  - 新增奇异零空间原始残差暴涨回滚守卫（跟踪 `prevMaxAbsR`，当 `curMaxAbsR > prevMaxAbsR * degradeFactor && curBerr > berrTarget` 时强制回滚），解决 `cond-mat-2005` 等结构奇异矩阵因 `||x||` 同步放大拉低归一化指标而漏回滚的问题（实测 `cond-mat-2005` 与原生一致步 1 回滚、`res=1.949e+29`、`detExact=1`）；
  - 将 `ExecuteSolveAndRefine` 中 `ws.refSavedRhs` 拷贝移至 `ExecuteSolveAndRefine1Pipelined` 之后，原地 `sol == rhs` 流水线路径零额外拷贝。
- `releases/v6.1.1/REPORT.md` & `releases/v6.1/REPORT.md`：更新对内汇报与 Issue #1 正式回应口径，明确建议内部直接替换 `Solve + Refine` 全流程并提供约 25 行 `BackSolveRefac.cpp` 接入参考代码。

---

## [v6.1] - 2026-12-11 (Merged from `feat/v6.1-internal-x86-opt`)

### 变更摘要（响应 GitHub Issue #1 内部 x86 集成反馈：零缺页重分解冷路径、稠密 SIMD 微内核升级与跨 NUMA/满核调度精修）
直接针对 NCSolver 内部 76 核 2-NUMA Intel Xeon（METIS + `deterministicParallel=true` + 重分解单次冷回代）反馈报告（[Issue #1](https://github.com/cantonherman/LLM4NCS/issues/1)）中暴露的四类瓶颈与回归（`Spielman`/`boyd1` 冷重分解、`cond-mat-2005` 跨槽与屏障、`nlpkkt120`/稠密大因子、8t 无增益及单 NUMA 32t 满核亲和与 Roofline 误限流），在不修改任何核心外部接口签名（`BackSolveRefac.cpp` 零改动）且严格遵守 0 `memset`、0 `reserved[]`、`-std=c++17 -O2/-O3 -Wall -Wextra -Werror` 的前提下完成 `v6.1` 全线优化：

### 变更文件清单（相对 `v6.0`）
- `src/solve_plan.hpp`：
  - **消除冷重分解 `BuildNumericPlan` 内存页故障风暴**：移除 `permScale` 预分配（`identityOldToNew` 回代路径直接双预取 `rhsIn[idx] * f.rhsScale[idx]`，多步精化按需惰性构建线程安全 `getOrBuildPermScale()`）；`identityOldToNew==true` 时跳过 `newToOld`/`inGatherIdx` 分配（大 $n$ 省 334+ MB）；`numSwapPairs==0`/`num2x2==0` 时零字节零扫描跳过 `swapOff`/`p2x2Off`，非零大 `nSup>=131072` 改为两遍并行前缀和；支持从 `planCache` 中 `use_count()==1` 的同 `sym` 失效计划回收已缺页 `AlignedBuffer`。
  - **修复 `wDiv` 底树负载均衡截断**：移除 `nSup >= 65536` 下 `wDiv = min(T, 20)` 截断，恢复 `wDiv = T`（消除 `Spielman_k300` 32t 底树 `1.28x` 不均衡）。
  - **精确关键路径代价守卫 + 解锁中等 `bigChain` 重叠**：前代 `fwdOverlapNext` 与回代 `bwdLookaheadNext` 下调门槛 `mp >= 48 → mp >= 12`（在 `cond-mat-2005` 解锁百余层单大节点重叠、屏障近乎减半），同时增加 `lda - split >= 96*(Ttop-1)` 与精确关键路径不等式守卫（根除 `T=32` 超大 3D 分隔面 `tid==0` 过载）；`TopMacroChainDag` 增加 `dag.nChains >= 2` 守卫。
  - **步长感知 `fwdUseRowPart` 与受限 `bwdUseDyn`**：`fwdUseRowPart` 引入 `minAvgSlice = max(64, maxLdaLv/128)` 与均衡门限；`bwdUseDyn` 启用 `maxW <= 1.5 * avgThreadW` 确定性动态单屏障分发；`BuildNumericPlan` 计算 `localizeLatencyBound` 标志传给拓扑排布。
- `src/platform_arch.hpp`：
  - **2-NUMA 延迟受限小因子单槽本地化 + 多 NUMA Roofline 顶树预算**：在均匀 2-NUMA（Intel Xeon 8378C）上，大因子保持全槽无绑核满带宽，但对 `localizeLatencyBound`（`<256MB && topLv>=32 && 薄顶树` 如 `cond-mat-2005`）锁定至调用方本地槽；`recommendedTopThreads` 推广至多 NUMA（胖顶树保满 `hwCap`，薄大链限单槽 `perNuma=16`，纯薄小顶树限 `8`）。
  - **修复单 NUMA 满核（`T >= totalPhysCores`）亲和冲突与 Roofline 阈值**：恢复单 NUMA `T >= totalPhysCores → -1`（消除 `tid==0` 未迁移引发的 9-on-8 CCD SMT 碰撞及首调迁移毛刺，同时保留 `T=8/16` 四 CCD 摊平）；将 `bwThreshold` 校准为 `clamp(L3/16, 200K, 328K)`（~2 MB/层），单 NUMA 重 `bigChain`（`nBigLevels>=16`）保满核，微小顶树（`topWork < 64K` 如 `boyd1/boyd2`）免 `HybridGate` 直接返回 `T`；`HybridGate::waitParked` 休眠前自旋提升至 `16384` 次（~60us）。
- `src/simd_kernels.hpp`：
  - 5 套后端（AVX-512 / AVX2 / SVE / NEON / Scalar）统一升级 `L21GemvTileColOuter1` 至 **16 KB L1 块（`acc[2048]`）**（保持 `cnt >= 128` 保护小面板寄存器微内核）；
  - AVX-512 `L21GemvTileColOuter1` 升级 **4 累加器（`k+=32`）**、AVX2 升级 **2 累加器（`k+=8`）**；AVX-512 `L21TransGatherGemv1` 升级 **双累加器（`k+=16`, 16 ZMM）**，同时收紧 `kBlock` 门槛 `m <= 16 → m <= 8`。
- `src/iter_refine.hpp` & `tests/test_v6_unit_ir.cpp`：适配惰性 `getOrBuildPermScale()` 与 `swapOffPtr()`/`p2x2OffPtr()` 空指针快路径，补充 1-NUMA/2-NUMA 76C Xeon/4-NUMA 160C ARM64 `v6.1` 拓扑单元断言。

### 独占计算节点验证结果（AMD EPYC 9T24 32C, Slurm `--exclusive`, `logs/v6.1/`）
- **24 矩阵 METIS `det=1`（对齐 Issue #1 重分解冷解 `refac1` 口径，72/72 `det_exact=1`）**：
  - **`T=8`**：`v6.1/v5.2 = 0.8472`（**-15.3%**，**13 胜 / 11 平 / 0 负**），`v6.1/v6.0 = 0.8706`，对 Native32 加速比 `3.82x → 4.51x`；稳态 `0.9607`；
  - **`T=16`**：`v6.1/v5.2 = 0.7168`（**-28.3%**，**19 胜 / 4 平 / 1 负**），`v6.1/v6.0 = 0.6474`，对 Native32 加速比 `4.28x → 5.97x`；稳态 `0.8864`；
  - **`T=32`**：`v6.1/v5.2 = 0.8181`（**-18.2%**），`v6.1/v6.0 = 0.6752`（**-32.5%**），对 Native32 加速比 `5.10x → 6.23x`；稳态 `0.9901`（对 `v6.0` `0.8704`）；
  - **关键痛点逆转**：`Spielman_k300..k600` `refac1` 全线程组提速 **1.6x–3.7x**（32t `k600 0.267x`）；`cond-mat-2005`（8t `0.789x`、16t `0.137x`、32t `0.947x`）；`boyd1`（8t `0.784x`、16t `0.564x`、32t `0.238x` vs v6.0）；`mouse_gene` 32t 由 `v6.0` `86.29ms` 恢复至 `37.27ms`（`0.432x`）；`nlpkkt120` 8t/16t 全胜且 32t 稳态较 `v6.0` 提速 **-103ms（`0.922x`）**；`Cube_Coup`/`Long_Coup`/`Si41Ge41H72` 全线刷新最优。
- **6 矩阵 SCOTCH 回归（`det=0/1` × `T=8/16/32`，36/36 `det_exact=1`）**：`det=0`（`0.979/0.977/0.955`）、`det=1`（`1.010/0.976/0.956`）保持稳健领先。
- **合规与单测**：`tests/test_v6_unit_ir.cpp` 在 `auto`/`avx2`/`scalar` 三种 ISA 下全部 `fails=0`；`-O2`/`-O3 -Wall -Wextra -Werror` 零告警；0 `memset`、0 `reserved[]`。

---

## [v6.0] - 2026-12-10 (Merged from `feat/v6.0-dataflow-overlap`)

### 变更摘要（单右端项架构创新：无全局屏障顶树数据流、Roofline L3 弹性调度与回代-迭代精化子树级流水重叠）
针对多核扩展性瓶颈（`v5.2` 在 `T=16→32` 时底树良好扩展但顶树因 86–1,010 次全局同步屏障、原子 CAS 竞争与 SMT 同核碰撞大幅劣化，以及迭代精化与回代完全串行割裂导致重复置换、池重入与缓存冷启动），在不破坏任何既有核心接口与跨平台（x86_64 AVX-512/AVX2 + ARM64 SVE/NEON + Scalar）兼容性的前提下，完成 **四大单右端项数据流与调度架构创新**，并将**确定性并行（`det=1`, `memcmp == 0`）**与**迭代精化（IR）**作为一等核心能力原生融合：

### 变更文件清单（相对 `v5.2`）
- `src/platform_arch.hpp`：
  - **Roofline L3 域弹性顶树线程预算 `recommendedTopThreads()` & `HybridGate`**：基于单层顶树工作量与单 L3 域容量不变量（`avgWorkPerLevel = topWork / nTopLevels` 对比 `L3_domain / 4`）自动区分两类场景：
    - 带宽受限胖顶树（`>= L3/4`，如 `mouse_gene`、`Ga19As19H42`、`CurlCurl_2`、`nlpkkt80`）：保持全核跨全 CCD 并行；
    - 延迟受限薄顶树（`< L3/4`，如 `ca2010`、`ecology1`、`boyd2`、`Spielman_k300`）：将顶树收缩至单 L3 域物理核（如单 CCD 8 核，零跨 CCD 屏障跳数），并通过 `HybridGate`（短自旋 `1024` 次后进入 `std::condition_variable` 零 CPU 休眠，含 ARM64 弱内存序 `seq_cst` Dekker 护栏）停泊多余线程，释放睿频并避免 OS 抢占；
  - **单 NUMA 全物理核 L3 域均匀分布（`T <= totalPhysCores`）**：将单 NUMA 多 CCD 机器的 L3 连续绑核上限由 `totalPhysCores / 2` 提升至 `totalPhysCores`，根治 `T=32` 未绑核时主线程 `tid == 0` 与工作线程发生 SMT 同核碰撞导致的性能腰斩；均匀 2-NUMA（Xeon 8378C）与层次化 4-NUMA（ARM64 160C）策略完全保持不变；
  - 新增零 `libnuma` 批量地址物理 NUMA 查询 `queryAddressesNumaNodes()`（`SYS_move_pages`）、缓存行隔离无锁窃取双端队列 `WorkDeque`（本地 LIFO / 远端 FIFO 窃取）及调试环境变量 `NCS_LDL_BACKSOLVE_TOP_THREADS`。
- `src/solve_plan.hpp`：
  - **无全局屏障顶树宏链 DAG（`TopMacroChainDag`）**：对小超节点顶树森林收缩最大单子链，前代采用无队列**延续传递（Continuation-Passing）**驱动，回代采用深度优先 + `WorkDeque` 工作窃取驱动；彻底消除传统层级全局屏障与 `AtomicSubDouble` 竞争，统一使用确定性发送/拉取缓冲 `v6SendBuf` / `v6PullSegs`（单右端项 `det=0` 与 `det=1` 统一零原子）；
  - **大超节点前瞻重叠流水与行分块协同散射（`UpperLevel1`）**：基于 9 矩阵 X-ray 剖析实证（`topL21` 中 `87.9%–99.0%` 的行落在父节点之上 `rows_above_parent`，仅 `1%–12%` 落在父节点内 `rows_in_parent`）：
    - 前代单大节点 **Priority-Split 重叠**：`tid == 0` 优先散射极小段 `rows_in_parent` 后立即启动父节点 `L22(p)` TRSV，同时 `tid = 1..Ttop-1` 并行散射 90%–99% 的 `rows_above_parent`；
    - 回代单大节点 **Double-Buffered 前瞻重叠**：`tid == 0` 归约当前缓冲并执行 `L22^T(p)` + `rows_in_parent(c)`，同时 `tid = 1..Ttop-1` 并行预计算子节点 `rows_above_parent(c)`；
    - 多大节点（`nBig >= 2`）缓存行对齐**行分块协同前代散射**（整层降至 1 次屏障，带 `avgRowsPerActiveSlice >= 128` 粒度护栏）；
  - **融合输入置换与 NUMA Owner-Computes 底树调度**：将底树 `Step 0–2` 输入置换融合进 `botFwd`，将顶树输入置换融合进 `topBufReduce`（消除 `Step 0–2` 全局屏障）；多 NUMA 主机在 `BuildNumericPlan` 中基于 `SYS_move_pages` 批量探测构建 `numaThreadSubtrees`；提取 `ExecuteSubtreeFwd1` / `ExecuteSubtreeBwd1` / `PrepareTopTree1Iter` / `ExecuteTopTree1` 供迭代精化零拷贝复用；多右端项路径 `ExecuteBackSolveMulti` 保持 100% 原样。
- `src/iter_refine.hpp`：
  - **消除全部 `std::memset`**（12 处全部替换为 `std::fill_n` / 值初始化，实现全核心 0 `memset` 合规）；
  - **零原子单遍缓存驻留 SpMV & `||A||_inf`**：当 `n * nAct * T <= 6,291,456` 时（覆盖 `mouse_gene`、`cond-mat-2005`、`Ga19As19H42` 等稠密原矩阵至 `T=32`），利用上三角性质 `srcT <= tid` 单遍零原子规约（同时服务 `det=0` 与 `det=1`），将 `mouse_gene` 2 轮 SpMV 从 **181 ms 压缩至 ~4 ms（45x+ 提速）**；
  - **基于消元树分隔定理的子树级回代-迭代精化统一流水线（`PermutedSubtreeCsr` + `ExecuteSolveAndRefine1Pipelined`）**：9/9 实证确认 `crossSubtreeEdges == 0`（底树占原矩阵非零元 `71.5%–98.0%`），将整个单右端项 Solve + 多轮 IR 折叠进 **单次持久 `SpinPool::parallelRun`**，全程在置换空间 `xP`/`rP`/`bP` 内免去中间轮次随机置换，按子树背靠背在 L1/L2 热缓存内执行 `botBwd(st) → Fused Backup+Axpy(st) → Local SpMV(st)`（`!det` 且 `step == 0` 确认未收敛时非投机融合早启 `step-1 botFwd(st)`），回滚时直接从 `prevXP` 零拷贝反置换恢复，且 `det=1` 100% 位级对齐。
- `src/ncs_ext_backsolve.cpp`：
  - 基于 C++17 SFINAE（`ContextHasMatrixView`）兼容 NCSolver 3.7.3+ `ctx->hasMatrix`（`ctx->n/ptr/ids/val`）与旧版头文件零告警编译，零访问 `ctx->reserved[]`；默认保持纯回代路径零开销，显式开启 `NCS_LDL_BACKSOLVE_REFINE_STEPS=K` 时无缝路由至 `ExecuteSolveAndRefine`。
- `tests/test_v6_unit_ir.cpp`、`bench/benchmark_v6_ir.cpp`、`bench/ir_shim.cpp`、`scripts/make_release_bundle.sh`、`logs/v6.0/`、`releases/v6.0/`：新增零硬编码全量单元测试、跨版本交错迭代精化基准测试（`NatIR` vs `v5.2 IR` vs `v6.0 IR`）与 `v6.0` 离线交付包（`SHA256SUMS` 同步覆盖 `src/iter_refine.hpp` 与 `include/NcsLdlExtRefine.h`）。

### 3 节点独占计算节点（AMD EPYC 9T24 32C, Slurm `--exclusive`）核心验证结果
- **单右端项纯回代（`nRhs=1`）**：
  - **19 矩阵核心集（`T=16, det=0`）**：稳态几何平均 `v5.2 = 3.768x` → **`v6.0 (-O3) = 3.850x`**（**+2.25%**，`10W/6T/3L`）；亮点：`Cube_Coup_dt6 +21.1%`（`1011.37 → 835.31 ms`）、`nlpkkt80 +17.2%`（`339.98 → 290.07 ms`, `3.13x`）、`boyd2 +16.2%`、`Spielman_k300 +9.3%`（重分解首解 `+16.8%`）、`Long_Coup_dt0 +7.0%`（重分解首解 `+15.2%`）；`-O2`（`3.727x`）在 `nlpkkt80`（`290.19 ms`）、`Spielman_k300`、`Long_Coup_dt0`、`CurlCurl_2/3` 均优于 `v5.2 -O3`。
  - **9 矩阵 `T=8 det=0`**：`v5.2 = 3.879x` → **`v6.0 = 4.036x`**（**+3.83%**，`mouse_gene +29.6%`、`boyd2 +8.5%`）。
  - **9 矩阵 `T=32 det=0`（突破 32 核扩展瓶颈）**：`v5.2 = 3.226x` → **`v6.0 = 3.621x`**（**+12.30%**，`7W/0T/2L`，重分解首解 `+11.6%`）：`ca2010 +33.9%`、`Spielman_k300 +26.6%`、`boyd2 +21.0%`、`CurlCurl_2 +19.1%`、`mouse_gene +16.2%`（`45.58 ms`，**快于 `T=16`**）、`ecology1 +15.2%`、`Ga19As19H42 +4.3%`。
  - **9 矩阵 `T=32 det=1`（100% 位级对齐 `memcmp == 0`）**：`v5.2 = 2.821x` → **`v6.0 = 3.347x`**（**+18.91%**，`7W/1T/1L`）：`ca2010 +66.0%`、`ecology1 +39.1%`、`Spielman_k300 +27.5%`、`CurlCurl_2 +26.5%`、`mouse_gene +21.3%`（`45.72 ms`，**快于 `T=16 det=1`**）、`boyd2 +12.8%`、`nlpkkt80 +3.6%`。
  - **跨 ISA & Multi-RHS 回归校验**：`AVX2` 4 矩阵 `T=16` 较 `v5.2` **`+1.86%`**（`2W/2T/0L` 零回退）；`nRhs=4` 6 矩阵保持 `4.935x` 稳健。
- **统一求解 + 迭代精化（10 矩阵交错 A/B，`steps=2`，`NatIR` vs `v5.2 IR` vs `v6.0 Pipelined IR`）**：
  - `T=8  det=0`：较原生 **`5.225x`**，较 `v5.2 IR` **`1.234x (+23.41%)`**；
  - `T=16 det=0`：较原生 **`5.690x`**，较 `v5.2 IR` **`1.234x (+23.40%)`**（**10/10 全胜**，`mouse_gene 2.56x / 9.38x Nat`、`boyd2 1.65x / 6.40x Nat`、`mario002 1.46x`、`ecology1 11.99x Nat`）；
  - `T=16 det=1`（**10/10 位级对齐**）：较原生 **`5.859x`**，较 `v5.2 IR` **`1.497x (+49.68%)`**（**10/10 全胜**，`mario002 2.99x`、`ca2010 2.11x`、`Spielman_k300 1.69x`、`ecology1 1.64x / 13.78x Nat`、`boyd2 1.62x`、`Spielman_k200 1.40x`）；
  - `T=32 det=0`：较原生 **`5.968x`**，较 `v5.2 IR` **`1.754x (+75.44%)`**（**10/10 全胜**，`boyd2 3.26x`、`ecology1 2.93x / 12.31x Nat`、`mario002 2.81x`、`mouse_gene 2.32x / 10.11x Nat`、`ca2010 1.72x`、`CurlCurl_2 1.49x`、`Spielman_k200 1.41x`）；
  - `T=32 det=1`（**10/10 位级对齐**）：较原生 **`5.254x`**，较 `v5.2 IR` **`1.994x (+99.41% — 近 2 倍提速!)`**（**10/10 全胜**，`mario002 4.04x`、`boyd2 3.77x`、`ca2010 3.21x`、`ecology1 1.99x`、`Spielman_k300 1.98x`、`Spielman_k200 1.84x`、`mouse_gene 1.56x / 10.58x Nat` (`98.24 ms`, 快于 `T=16`)、`CurlCurl_2 1.45x`、`Ga19As19H42 1.22x`）。
- **测试与合入红线**：
  - 9 矩阵单元测试（多 NUMA 策略、`HybridGate` 32t×200、`WorkDeque` 4096 并发窃取、Pure BackSolve `T=1/8/16/32 det=1`、`nRhs=4`、IR `det=1`、3.7.3 `ctx->hasMatrix` 钩子、强制发散位级回滚、`avx2`/`scalar` 兼容）全部 **0 失败**；
  - `memset` 计数 = **0**、`ctx->reserved[]` 源码使用 = **0**、`-std=c++17 -O2/-O3 -Wall -Wextra -Werror` **零告警**。

---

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
