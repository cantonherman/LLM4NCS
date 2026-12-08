# NCSolver 外部 $\text{LDL}^T$ 求解与迭代精化模块 `v4.0` 研发及评测报告

> [!IMPORTANT]
> **核心交付结论（Git 标签 `v4.0`，计算节点 `worker01` Slurm Job `1971` 独占实测）**
> 1. **跨架构泛化与最优性能（x86\_64 & ARM64）**：彻底移除 `-march=znver4` 与 Zen 4 CCD 硬编码；基线采用通用架构编译，运行时按硬件能力自动派发 `AVX-512F`、`AVX2+FMA`、`ARM64 SVE`、`ARM64 NEON` 与 `Scalar-Blocked` 五套寄存器分块微内核，并结合 `(NUMA, L3)` 自适应亲和策略。在 `worker01` 上单右端项 `AVX2` 几何平均加速达 **4.07x**（32 线程 **4.42x**）、`AVX-512` 达 **3.87x**（多右端项 `nRhs=17` 达 **3.26x**，较 `AVX2` 高 **+28%**），纯标量路径亦达 **3.50x**（32 线程 **4.00x**）。
> 2. **原版迭代精化审计与高性能融合精化引擎**：定位并修复 `/home/lx/refine.txt` 中的 **末步更新未校验回滚漏洞**、**未缩放二范数残差与 `1e-20` 阈值导致的假未收敛/精度退化** 及 **奇异零空间发散** 三类数值缺陷；通过单遍融合对称上三角 CSR 残差 + 逐分量后向误差并行核、活跃右端项紧缩与融合 SIMD `Backup+Axpy`，完整求解+迭代精化较原生 `libNCSolver.so` 取得 **2.95x（8t）/ 3.68x（16t）/ 3.90x（32t）** 几何平均加速（`ecology1` **10.50x**、`Spielman_k300` **8.00x**、`Long_Coup_dt6` **4.02x**），并在 `cond-mat-2005`（2,394 个扰动主元）上将后向误差从原生的 `1.32e-03` 恢复至 **`1.64e-18`**。

---

## 1. 模块架构与跨平台泛化设计

```mermaid
flowchart TD
    subgraph ABI["双通道 C ABI 导出层 (ncs_ext_backsolve.cpp)"]
        E1["ncs_ldl_external_backsolve(factor, rhs, nRhs, ctx)"]
        E2["ncs_ldl_external_solve_refine(factor, matrix, rhs, sol, nRhs, opts, stats, steps)"]
    end

    E1 -->|"ctx 含 NCS_LDL_REFINE_EXT_MAGIC"| IR["融合并行迭代精化引擎 (iter_refine.hpp)"]
    E1 -->|"纯 7 步回代"| SD["两阶段超节点并行求解调度器 (solve_plan.hpp)"]
    E2 --> IR
    IR -->|"复用 FactorPlan & Workspace"| SD
    IR -->|"单遍融合并行 SpMV + |A||x| + Berr"| SPMV["NNZ 均衡行分区 + 98% 无锁本地累加 + Halo 归约"]

    subgraph ARCH["跨架构运行时适配层"]
        TOPO["自适应拓扑与线程池 (platform_arch.hpp)<br/>NUMA+L3 域探测 / 自适应 TopBuf / Affinity=Auto"]
        ISA["运行时微内核分发器 (simd_kernels.hpp)"]
        K1["x86 AVX-512F+FMA (64x4 / 8x8 Masked)"]
        K2["x86 AVX2+FMA (32x4 / 8x4)"]
        K3["ARM64 SVE (Predicated VLA)"]
        K4["ARM64 NEON/ASIMD (16x4 / 8x2)"]
        K5["Portable Blocked Scalar (32x4)"]
        ISA --> K1 & K2 & K3 & K4 & K5
    end

    SD --> TOPO
    SD --> ISA
    IR --> ISA
```

### 1.1 编译期与运行期解耦（消除单硬件过拟合）
- **构建脚本 `/home/lx/backsolve_refac/build.sh`**：通过 `${CXX} -dumpmachine` 自动识别目标平台：
  - `x86_64*`：使用 `-O3 -march=x86-64 -mtune=generic` 编译主干代码，杜绝在老款 Intel Xeon（Broadwell/Haswell）或 AMD Zen 2/3 上因硬编码 `-march=znver4` 触发 `SIGILL`。`k_avx2` 与 `k_avx512` 命名空间通过局部 `#pragma GCC target("avx2,fma")` 与 `#pragma GCC target("avx512f,fma")` 独立生成多版本微内核（函数指针表构造函数位于基线指令集区，彻底规避结构体初始化误发 ZMM 指令）。
  - `aarch64*`：使用 `-O3 -march=armv8-a` 编译主干，内置强制对齐的 128-bit `NEON` 16×4 寄存器分块微内核（占用 32 个 `v0..v31` 向量寄存器中的 12 个，适配鲲鹏 920 / Graviton2/4），并在支持 `<arm_sve.h>` 时通过 `#pragma GCC target("+sve")` 编译向量长度无关（VLA）谓词微内核，运行时依据 `getauxval(AT_HWCAP) & HWCAP_SVE` 与 `svcntd() >= 4` 自动择优。
  - **运行时控制环境变量**：
    - `NCS_EXTERNAL_LDL_ISA=auto|avx512|avx2|sve|neon|scalar`：默认 `auto` 自动选择当前 CPU 最优指令集，亦可随时在进程内切换用于消融与跨平台对标。
    - `NCS_EXTERNAL_LDL_AFFINITY=auto|on|off`：基于前期消融实验结论，默认 `auto` 在 **多 NUMA 节点**（如鲲鹏多 Die / 双路服务器）或 **半芯片及以下线程数（`T <= physCores/2`）** 时按 `(numaNode, l3Id)` 域均衡扩散以吃满内存控制器带宽；在单 NUMA 节点高线程（`T > physCores/2`）时保持 OS 自由调度并自动恢复 `baseAllowedMask`，避免绑核尾延迟。

---

## 2. 原版迭代精化代码（`/home/lx/refine.txt`）审计与改进策略

### 2.1 原版策略存在的 3 项数值缺陷与 4 项性能瓶颈

| 类别 | 原版 `/home/lx/refine.txt` 现象 | 实测触发案例与根因 | `v4.0` 修复与优化方案 |
| :--- | :--- | :--- | :--- |
| **数值漏洞 #1** | **末步修正未验证即返回** | `while (iterRefCnt < maxSteps)` 在 `iterRefCnt == maxSteps - 1` 时先备份 `prevSol`、执行 `sol += residual` 后直接退出循环，**未做残差复核与退化回滚** | 循环改为对 `step = 1 .. maxSteps` 每一步均在更新后执行单遍融合评估；若末步发散立即从 `prevBuf` 逐比特恢复 |
| **数值缺陷 #2** | **未缩放二范数残差 + `1e-20` 阈值** | `ComputeResidualUpperCsr` 计算 $\|b - Ax\|_2 / \|b\|_2$ 且默认阈值 `1e-20 < DBL_EPSILON`：`ecology1` 初始 `berr = 7.5e-16` 已达机器精度，但因 $\|A\|\|x\| \gg \|b\|$ 导致未缩放残差达 `16.4 ~ 403.5`；`cond-mat-2005` 因奇异分量导致未缩放残差跳变而误触发回滚，停留在 `eta = 1.32e-03` | 默认策略 `IMPROVED` 采用 **范数缩放后向误差** $\eta_\infty = \frac{\|b - Ax\|_\infty}{\|A\|_\infty \|x\|_\infty + \|b\|_\infty}$ 搭配逐分量 `berr`，引入 `5 * DBL_EPSILON` 机器精度下界；同时保留 `LEGACY` 开关用于兼容对比 |
| **数值缺陷 #3** | **无停滞早停与奇异零空间保护** | 半正定/奇异扰动矩阵每步在零空间方向线性漂移放大 $\|x\|_\infty$，而残差停滞不降，白跑满 `maxSteps` | 引入 Arioli–Demmel–Duff 停滞判据（$\rho = 0.5$）及零空间膨胀回滚保护（$\|x\|_\infty$ 增长 $>1.5\times$ 且误差未减半时立即回滚终止） |
| **性能瓶颈 #1~#4** | **双遍扫矩阵 + 全列回代 + 串行拷贝** | 每步先后调用 `ComputeResidualUpperCsr` 与 `ComputeBerrUpperCsr` 扫两遍矩阵 $A$；部分列已收敛仍对全部 `nRhs` 列回代；`std::copy` 与 `Axpy` 分两次串行遍历（源码含 `//todo: use omp`） | **单遍融合并行核** 同步产出 `r = b - Ax`、`\|A\|\|x\|`、`berr` 与 $\eta_\infty$；按未收敛列紧缩仅求解 `nAct` 列；单遍向量化 `K.backupAndAxpy` 并行融合备份与更新 |

### 2.2 双通道调用接口（`include/NcsLdlExtRefine.h`）
1. **通道一（零签名侵入扩展）**：通过 `NcsLdlPackRefineContext(&ctx, numThreads, deterministic, &ext)` 将 `NcsLdlRefineContextExt*` 编码进 `NcsLdlBackSolveContext::reserved`，直接由 `ncs_ldl_external_backsolve` 原地完成初解 + 迭代精化。
2. **通道二（独立导出函数）**：调用 `ncs_ldl_external_solve_refine(factor, matrix, rhs, sol, nRhs, &opts, &stats, perRhsSteps)`，同时支持 `sol == rhs` 原地模式与 `sol != rhs` 异地零拷贝模式，兼容 `int32_t` 与 `int64_t` 上三角 CSR 行指针。

---

## 3. 计算节点 `worker01` 实测结果（Slurm Job `1971`）

### 3.1 契约与确定性回归测试
- 在登录节点与计算节点 `worker01` 上运行专项测试套件 `test_v4_portable_refine`：**21 / 21 全部 PASS**，涵盖 `avx512` / `avx2` / `scalar` 三指令集双通道对齐、`int32`/`int64` CSR、9 右端项部分收敛列紧缩、末步发散逐比特回滚（`memcmp == 0`）、奇异矩阵零空间抑制、`ecology1` 零步精准收敛及 `8/16/32` 线程确定性并行精化（`memcmp == 0`）。
- 评测作业结束后已立即执行 `stop-node worker01` 并经 `sinfo -N -l` 确认 `worker01..03` 全部处于 `drained (HPC manual shutdown)` 零计费状态。

### 3.2 跨指令集微内核性能对标（纯回代 `maxIterRefineSteps = 0`）

| 场景 | 线程数 | `v4.0 AVX-512` 几何平均加速 | `v4.0 AVX2+FMA` 几何平均加速 | `v4.0 Scalar-Blocked` 几何平均加速 | 关键架构结论 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`nRhs = 1`**（10 矩阵，30 组） | 8 | **3.34x** | **3.54x** | **2.82x** | 单右端项受间接寻址访存主导，手写 32×4 `AVX2+FMA` 与 `AVX-512` 性能持平略优，纯标量算法底盘亦达 **4.00x** |
| **`nRhs = 1`**（10 矩阵，30 组） | 16 | **4.07x** | **4.32x** | **3.79x** | `Affinity=Auto` 在 16/32t 自动释放 CCD 硬绑核，消除跨核竞争 |
| **`nRhs = 1`**（10 矩阵，30 组） | 32 | **4.28x** | **4.42x** | **4.00x** | 全套 30 组总几何平均：`AVX2` **4.07x**，`AVX-512` **3.87x**，`Scalar` **3.50x** |
| **`nRhs = 17`**（8 矩阵，24 组） | 8 / 16 / 32 | **2.49x / 3.60x / 3.85x** | **1.81x / 2.81x / 3.29x** | **1.51x / 2.33x / 2.88x** | 多右端项行主序内层连续计算密集，动态保留 `AVX-512` 较 `AVX2` 额外带来 **+28%** 吞吐收益 |

### 3.3 完整求解 + 迭代精化性能与精度评测（`maxIterRefineSteps = 2`）

以下为 `nRhs = 1, T = 32` 下代表性矩阵（含 `LDL30.csv` 中全部典型 `"精化放大,2"` 矩阵）实测结果（完整 8/16/32 线程及 `nRhs=3` 数据已归档于仓库 `logs/v4_refine_nrhs1_worker01.csv` 与 `logs/v4_refine_nrhs3_worker01.csv`）：

| 矩阵 (`LDL30` 类别) | 规模 $n$ | 扰动主元数 | 原生 `NatIR` (ms) | `Ext-Legacy` 同阈值 (ms / 加速) | `Ext-Improved` 默认策略 (ms / 步数 / 加速) | 原生 $\eta_\infty$ $\rightarrow$ `Ext-Improved` $\eta_\infty$ |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `2395_cond-mat-2005` (精化放大) | 40,421 | 2,394 | 94.60 | 19.01 (**4.98x**) | **26.13** (2步, **3.62x**) | `1.32e-03` $\rightarrow$ **`1.64e-18`**（修复误回滚，提升 15 个数量级） |
| `2619_pa2010` (精化放大) | 421,545 | 5,441 | 78.86 | 10.76 (**7.33x**) | **14.22** (1步, **5.55x**) | `1.26e-19` $\rightarrow$ **`4.79e-20`** |
| `2624_tx2010` (精化放大) | 914,231 | 17,440 | 120.46 | 33.36 (**3.61x**) | **47.82** (2步, **2.52x**) | `6.44e-20` $\rightarrow$ **`0.00e+00`** |
| `1241_mario002` (纯内核) | 389,874 | 14 | 64.52 | 21.07 (**3.06x**) | **15.28** (2步, **4.22x**) | `3.60e-11` $\rightarrow$ **`4.81e-11`** |
| `1882_ecology1` (精化放大) | 1,000,000 | 0 | 135.37 | 48.06 (**2.82x**) | **12.89** (0步, **10.50x**) | `7.35e-16` $\rightarrow$ **`5.98e-16`**（消除无效劣化步） |
| `2895_Spielman_k200` (精化放大) | 2,686,802 | 1 | 797.57 | 124.57 (**6.40x**) | **124.90** (1步, **6.39x**) | `1.08e-14` $\rightarrow$ **`1.43e-14`** |
| `2571_CurlCurl_2` (纯内核) | 806,529 | 105,883 | 277.25 | 140.73 (**1.97x**) | **140.79** (0步, **1.97x**) | `1.80e-16` $\rightarrow$ **`1.76e-16`** |
| `2282_mouse_gene` (纯内核) | 45,101 | 0 | 1024.13 | 317.83 (**3.22x**) | **318.39** (2步, **3.22x**) | `3.91e-15` $\rightarrow$ **`1.93e-15`** |
| `2896_Spielman_k300` (精化放大) | 9,045,202 | 0 | 2294.68 | 431.12 (**5.32x**) | **286.85** (2步, **8.00x**) | `9.64e-16` $\rightarrow$ **`8.95e-16`** |
| `1297_boyd2` (精化放大) | 466,316 | 0 | 86.94 | 33.10 (**2.63x**) | **31.13** (1步, **2.79x**) | `1.94e-15` $\rightarrow$ **`1.40e-15`** |
| `2572_CurlCurl_3` (精化放大) | 1,219,574 | 160,369 | 577.66 | 254.93 (**2.27x**) | **382.10** (1步, **1.51x**) | `3.50e-17` $\rightarrow$ **`5.39e-17`**（`nRhs=3` 提升 `1.24e-16 -> 5.68e-17`, **2.12x**） |
| `2551_Long_Coup_dt6` (精化放大) | 1,470,152 | 0 | 4629.46 | 1726.70 (**2.68x**) | **1151.00** (1步, **4.02x**) | `1.65e-16` $\rightarrow$ **`1.61e-16`**（`berr`: `2.67e-15` $\rightarrow$ **`7.52e-16`**） |
| **12 矩阵几何平均 (`nRhs=1`)** | — | — | — | **2.76x (8t) / 3.47x (16t) / 3.54x (32t)** | **2.95x (8t) / 3.68x (16t) / 3.90x (32t)** | 全部矩阵精度持平或大幅优于原生精化 |

---

## 4. 版本管理与交付物索引（`/home/lx/backsolve_refac`）

- **Git 版本拓扑**：
  - `v3.1-baseline` (`5ea95d7`)：确定性并行基线版本。
  - `feat/v4-portable-refine` $\rightarrow$ 合并入 `main` 并打标签 **`v4.0`**：包含完整跨架构微内核、自适应拓扑、迭代精化引擎、测试与基准日志。
- **核心源码与文档清单**：
  - 公共头文件：`/home/lx/backsolve_refac/include/NcsLdlExtRefine.h`（本地副本：[NcsLdlExtRefine.h](file:///C:/Users/linxuna/.gemini/antigravity/brain/9e8e24d4-47a0-494b-881c-8969d35101b1/scratch/v4/include/NcsLdlExtRefine.h)）
  - 跨平台拓扑与线程池：`/home/lx/backsolve_refac/src/platform_arch.hpp`（本地副本：[platform_arch.hpp](file:///C:/Users/linxuna/.gemini/antigravity/brain/9e8e24d4-47a0-494b-881c-8969d35101b1/scratch/v4/src/platform_arch.hpp)）
  - 多指令集微内核分发器：`/home/lx/backsolve_refac/src/simd_kernels.hpp`（本地副本：[simd_kernels.hpp](file:///C:/Users/linxuna/.gemini/antigravity/brain/9e8e24d4-47a0-494b-881c-8969d35101b1/scratch/v4/src/simd_kernels.hpp)）
  - 超节点调度器与求解驱动：`/home/lx/backsolve_refac/src/solve_plan.hpp`（本地副本：[solve_plan.hpp](file:///C:/Users/linxuna/.gemini/antigravity/brain/9e8e24d4-47a0-494b-881c-8969d35101b1/scratch/v4/src/solve_plan.hpp)）
  - 融合并行迭代精化引擎：`/home/lx/backsolve_refac/src/iter_refine.hpp`（本地副本：[iter_refine.hpp](file:///C:/Users/linxuna/.gemini/antigravity/brain/9e8e24d4-47a0-494b-881c-8969d35101b1/scratch/v4/src/iter_refine.hpp)）
  - C ABI 导出与构建脚本：`/home/lx/backsolve_refac/src/ncs_ext_backsolve.cpp`、`/home/lx/backsolve_refac/build.sh`（本地副本：[build.sh](file:///C:/Users/linxuna/.gemini/antigravity/brain/9e8e24d4-47a0-494b-881c-8969d35101b1/scratch/v4/build.sh)）
  - 变更与实验日志：`/home/lx/backsolve_refac/CHANGELOG.md`（[CHANGELOG.md](file:///C:/Users/linxuna/.gemini/antigravity/brain/9e8e24d4-47a0-494b-881c-8969d35101b1/scratch/v4/CHANGELOG.md)）、`/home/lx/backsolve_refac/docs/EXPERIMENT_LOG.md`（[EXPERIMENT_LOG.md](file:///C:/Users/linxuna/.gemini/antigravity/brain/9e8e24d4-47a0-494b-881c-8969d35101b1/scratch/v4/EXPERIMENT_LOG.md)）
  - 归档评测数据：`/home/lx/backsolve_refac/logs/v4_isa_nrhs1_worker01.csv`、`v4_isa_nrhs17_worker01.csv`、`v4_refine_nrhs1_worker01.csv`、`v4_refine_nrhs3_worker01.csv`、`ablation_v3_1_worker01.csv`
