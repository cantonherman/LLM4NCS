# LLM4NCS — High-Performance Supernodal LDL^T BackSolve Module

Cross-architecture (`x86_64` AVX-512 / AVX2+FMA & `aarch64` SVE / NEON), C++17 zero-warning, zero-`memset`, deterministic-capable parallel supernodal $LDL^T$ BackSolve core designed for NCSolver integration.

---

## Repository Layout

```text
.
├── README.md                        # Project overview, build & benchmark guide
├── VERSION                          # Current release version & commit SHA
├── SHA256SUMS                       # Verifiable SHA-256 checksums for core delivery files
├── CHANGELOG.md                     # Cumulative version release notes (v3.1 -> v4.0 -> v5.0 -> v5.1)
├── build.sh                         # Portable C++17 -Wall -Wextra -Werror shared-library build script
├── src/                             # Core delivery sources
│   ├── platform_arch.hpp            # [Core] C++17 lock-free atomics, multi-NUMA-safe topology & spin pool
│   ├── simd_kernels.hpp             # [Core] Runtime multi-ISA micro-kernels (128-row AVX-512/AVX2/SVE/NEON/Scalar)
│   ├── solve_plan.hpp               # [Core] SymbolicPlan/NumericAux split cache, parallel permScale & balanced bigNodes
│   ├── ncs_ext_backsolve.cpp        # Thin external .so entry point (NCSolver 3.7.3+ ABI compliant)
│   ├── exports.map                  # Shared library symbol export map
│   └── iter_refine.hpp              # Reference external iterative refinement implementation (v4.0)
├── include/
│   └── NcsLdlExtRefine.h            # Reference C ABI header for external iterative refinement (v4.0)
├── releases/                        # Unified per-version offline delivery bundles (ZIP-friendly!)
│   ├── GIT_HISTORY.md               # Offline git tag & commit history snapshot
│   ├── v5.1/
│   │   ├── REPORT.md                # Full v5.1 regression root-cause analysis & A/B verification report
│   │   ├── RELEASE_MANIFEST.md      # Commit SHA, SHA-256 checksums, changed files & git log snapshot
│   │   ├── SHA256SUMS               # Core delivery checksums (`sha256sum -c releases/v5.1/SHA256SUMS`)
│   │   └── diff_from_v5.0.patch     # Unified code diff vs v5.0 for offline review/patching
│   ├── v5.0/                        # v5.0 delivery bundle
│   ├── v4.0/                        # v4.0 delivery bundle
│   └── v3.1/                        # v3.1 acceptance bundle
├── bench/                           # Portable CLI dual-metric benchmark suite (zero hardcoded paths)
│   ├── benchmark_v5_dual.cpp        # Measures steady-state & first-solve-after-re-Factorize + accuracy + det
│   ├── run_v5_bench.py              # Multi-matrix orchestrator ("name path" list format)
│   └── mtx_reader.hpp               # Symmetric MatrixMarket (.mtx / .mtx.gz) upper-CSR reader
├── docs/
│   └── EXPERIMENT_LOG.md            # Cumulative experiment, ablation & architecture decision log
├── logs/                            # Raw benchmark CSV archives grouped by version
│   ├── v3.1/
│   ├── v4.0/
│   ├── v5.0/
│   └── v5.1/
├── scripts/
│   └── make_release_bundle.sh       # Generates RELEASE_MANIFEST.md + diff patch + SHA256SUMS + VERSION
└── archive/                         # Legacy v3/v4 test & profiling scripts (retained for traceability)
```

> **Internal Offline ZIP Integration (No GitHub / `.git` Required)**:
> - Check current package version: `cat VERSION`
> - Sync the 3 core headers in `src/` (`platform_arch.hpp`, `simd_kernels.hpp`, `solve_plan.hpp`) and verify file integrity offline via `sha256sum -c releases/v5.1/SHA256SUMS`.
> - Inspect full commit history, tags, and line-by-line changes offline via `releases/GIT_HISTORY.md`, `releases/v5.1/RELEASE_MANIFEST.md`, `releases/v5.1/diff_from_v5.0.patch`, and `releases/v5.1/REPORT.md`.

---

## Build Instructions (Strict C++17, Zero Warnings, Zero `memset`)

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
- `NCS_LDL_BACKSOLVE_ISA=auto|avx512|avx2|sve|neon|scalar`: Runtime SIMD backend override (default `auto`; legacy `NCS_EXTERNAL_LDL_ISA` fallback supported).
- `NCS_LDL_BACKSOLVE_AFFINITY=auto|off|spread|local`: Thread affinity policy (default `auto` — unconstrained on all multi-NUMA hosts; L3-spread only on 1-NUMA multi-CCD partial-chip; legacy `NCS_EXTERNAL_LDL_AFFINITY` fallback supported).
- `NCS_LDL_BACKSOLVE_DETERMINISTIC=0|1`: Enable bit-exact deterministic parallel forward/backward solve (`memcmp == 0`; legacy `NCS_EXTERNAL_LDL_DETERMINISTIC` fallback supported).

---

## Run Dual-Metric Benchmark

```bash
# Single matrix (reports both steady-state and first-solve immediately after re-Factorize)
./bench/benchmark_v5_dual --matrix /path/to/matrix.mtx.gz --so ./libncs_ext_backsolve.so \
    --threads 16 --nrhs 1 --rounds 7 --refac_rounds 1 --det 0 --header 1

# Matrix list ("name path" format)
python3 bench/run_v5_bench.py --bin ./bench/benchmark_v5_dual --so ./libncs_ext_backsolve.so \
    --matrix_list /path/to/matrices.txt --threads 16 --nrhs 1 --rounds 7 --refac_rounds 1 \
    --out logs/v5.1/custom_run.csv
```

---

## Version Milestones

| Version | Delivery Bundle | Key Highlights & Speedup |
|---|---|---|
| `v3.1-baseline` | `releases/v3.1/` | 4.08x (8t) / 4.30x (16t) / 4.49x (32t) on 30 matrices |
| `v4.0` | `releases/v4.0/` | BackSolve 3.87x–4.07x (`nRhs=1`); Solve+IR 3.49x–3.90x |
| `v5.0` | `releases/v5.0/` | C++17 zero-warning, `SymbolicPlan` reuse (97.1% retention), multi-RHS 20%–28% faster vs `v4.0` |
| `v5.1` | `releases/v5.1/` | Fixes multi-NUMA & single-RHS regressions vs `v4.0` (128-row pure-reg AVX-512, unpredicated SVE, parallel `permScale`, multi-NUMA unconstrained `Auto`, zero `memset`, `NCS_LDL_BACKSOLVE_*` env vars); re-Factorize 1st solve **0.814x** of `v4.0`, `nRhs=4/17` **0.41x / 0.40x** of `v4.0` |
