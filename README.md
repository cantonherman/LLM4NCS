# LLM4NCS — High-Performance Supernodal LDL^T BackSolve Module

Cross-architecture (`x86_64` AVX-512 / AVX2+FMA & `aarch64` SVE / NEON), C++17 zero-warning, deterministic-capable parallel supernodal $LDL^T$ BackSolve core designed for NCSolver integration.

---

## Repository Layout

```text
.
├── README.md                    # Project overview, build & benchmark guide
├── CHANGELOG.md                 # Cumulative version release notes (v3.1 -> v4.0 -> v5.0)
├── build.sh                     # Portable C++17 -Wall -Wextra -Werror shared-library build script
├── src/                         # Core delivery sources
│   ├── platform_arch.hpp        # [Core] C++17 lock-free atomics, NUMA-local topology & spin pool
│   ├── simd_kernels.hpp         # [Core] Runtime multi-ISA micro-kernels (AVX-512/AVX2/SVE/NEON/Scalar)
│   ├── solve_plan.hpp           # [Core] SymbolicPlan/NumericAux split cache & balanced top-tree scheduler
│   ├── ncs_ext_backsolve.cpp    # Thin external .so entry point (NCSolver 3.7.3+ ABI compliant)
│   ├── exports.map              # Shared library symbol export map
│   └── iter_refine.hpp          # Reference external iterative refinement implementation (v4.0)
├── include/
│   └── NcsLdlExtRefine.h        # Reference C ABI header for external iterative refinement (v4.0)
├── bench/                       # Portable CLI dual-metric benchmark suite (zero hardcoded paths)
│   ├── benchmark_v5_dual.cpp    # Measures steady-state & first-solve-after-re-Factorize + accuracy + det
│   ├── run_v5_bench.py          # Multi-matrix orchestrator ("name path" list format)
│   └── mtx_reader.hpp           # Symmetric MatrixMarket (.mtx / .mtx.gz) upper-CSR reader
├── docs/
│   ├── EXPERIMENT_LOG.md        # Cumulative experiment, ablation & architecture decision log
│   └── ACCEPTANCE_REPORT_v3.1.md # Historical v3.1 full-30 acceptance report
├── logs/                        # Raw benchmark CSV archives grouped by version
│   ├── v3.1/
│   ├── v4.0/
│   └── v5.0/
└── archive/                     # Legacy v3/v4 test & profiling scripts (retained for traceability)
```

> **Internal Code-Level Integration**: Only the 3 core headers in `src/` (`platform_arch.hpp`, `simd_kernels.hpp`, `solve_plan.hpp`) are needed to replace `SupernodalLDL::BackSolveCore`.

---

## Build Instructions (Strict C++17, Zero Warnings)

```bash
# Build external .so (verified zero-warning under both -O2 internal baseline and -O3)
NCS_ROOT=/path/to/NCSolver OPT_LEVEL=O2 ./build.sh
NCS_ROOT=/path/to/NCSolver OPT_LEVEL=O3 ./build.sh

# Build portable dual-metric benchmark harness
g++ -std=c++17 -O3 -Wall -Wextra -Werror -pthread -fopenmp \
    -I/path/to/openmpi/include -I"${NCS_ROOT}/include" -Ibench \
    bench/benchmark_v5_dual.cpp \
    -L"${NCS_ROOT}/lib" -L/path/to/openmpi/lib \
    -Wl,-rpath,"${NCS_ROOT}/lib":/path/to/openmpi/lib \
    -lNCSolver -lmpi -ldl -lz -o bench/benchmark_v5_dual
```

### Runtime Environment Controls
- `NCS_EXTERNAL_LDL_ISA=auto|avx512|avx2|sve|neon|scalar`: Runtime SIMD backend override (default `auto`).
- `NCS_EXTERNAL_LDL_AFFINITY=auto|local|spread|on|off`: Thread affinity policy (default `auto` — NUMA-local when `T` fits in one NUMA node).
- `NCS_EXTERNAL_LDL_DETERMINISTIC=0|1`: Enable bit-exact deterministic parallel forward/backward solve (`memcmp == 0`).

---

## Run Dual-Metric Benchmark

```bash
# Single matrix (reports both steady-state and first-solve immediately after re-Factorize)
./bench/benchmark_v5_dual --matrix /path/to/matrix.mtx.gz --so ./libncs_ext_backsolve.so \
    --threads 16 --nrhs 1 --rounds 5 --refac_rounds 1 --det 0 --header 1

# Matrix list ("name path" format)
python3 bench/run_v5_bench.py --bin ./bench/benchmark_v5_dual --so ./libncs_ext_backsolve.so \
    --matrix_list /path/to/matrices.txt --threads 16 --nrhs 1 --rounds 5 --refac_rounds 1 \
    --out logs/v5.0/custom_run.csv
```

---

## Version Milestones

| Version | Highlights | Key Speedup vs. Native |
|---|---|---|
| `v3.1-baseline` | Subtree + top-tree parallel scheduler, AVX-512 micro-kernels, `Send-Buffer Pull` deterministic mode | 4.08x (8t) / 4.30x (16t) / 4.49x (32t) on 30 matrices |
| `v4.0` | Cross-arch portable multi-ISA (`AVX-512/AVX2/SVE/NEON/Scalar`), adaptive topology, fused iterative refinement | BackSolve 3.87x–4.07x (`nRhs=1`); Solve+IR 3.49x–3.90x |
| `v5.0` | C++17 `-O2/-O3 -Wall -Wextra -Werror`, 3.7.3 ABI, NUMA-local `Auto` affinity, `k_sve` & 256-row dTLB-friendly tiling, `SymbolicPlan` reuse, balanced multi-`bigNode` parallelism | 16t `nRhs=1` steady **3.76x** / re-Factorize 1st **3.65x** (**97.1%** retention); `nRhs=4/17` **5.51x / 4.93x**; `det=1` **6/6** bit-exact |
