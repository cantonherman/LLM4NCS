# LLM4NCS — High-Performance Supernodal LDL^T BackSolve & Iterative Refinement Module

Cross-architecture (`x86_64` AVX-512 / AVX2+FMA & `aarch64` SVE / NEON + Scalar), C++17 zero-warning, zero-`memset`, deterministic-capable parallel supernodal $LDL^T$ BackSolve & unified Subtree-Pipelined Iterative Refinement core designed for NCSolver integration.

---

## Repository Layout

```text
.
├── README.md                        # Project overview, build & benchmark guide
├── VERSION                          # Current release version & commit SHA
├── SHA256SUMS                       # Verifiable SHA-256 checksums for core delivery files
├── CHANGELOG.md                     # Cumulative version release notes (v3.1 -> v4.0 -> v5.0 -> v5.1 -> v5.2 -> v6.0 -> v6.1 -> v6.1.1)
├── build.sh                         # Portable C++17 -Wall -Wextra -Werror shared-library build script
├── src/                             # Core delivery sources
│   ├── platform_arch.hpp            # [Core] C++17 lock-free atomics, Roofline L3 elastic budget, HybridGate, WorkDeque & NUMA placement
│   ├── simd_kernels.hpp             # [Core] Runtime multi-ISA micro-kernels (L1-tiled col-outer L21, STLF-free L21^T, 2*vl SVE)
│   ├── solve_plan.hpp               # [Core] Barrier-Free TopMacroChainDag, Priority-Split / Lookahead overlap & NUMA Owner-Computes
│   ├── iter_refine.hpp              # [Core] Zero-atomic cache-resident SpMV & Separator-Theorem Subtree-Pipelined Solve+IR
│   ├── ncs_ext_backsolve.cpp        # Thin external .so entry point (NCSolver 3.7.3+ ctx->hasMatrix SFINAE hook, 0 reserved[])
│   └── exports.map                  # Shared library symbol export map
├── include/
│   └── NcsLdlExtRefine.h            # C ABI header for unified Solve + Iterative Refinement
├── releases/                        # Unified per-version offline delivery bundles (ZIP-friendly!)
│   ├── GIT_HISTORY.md               # Offline git tag & commit history snapshot
│   ├── v6.1/
│   │   ├── REPORT.md                # Issue #1 cold-refac, dense SIMD & multi-NUMA/full-chip tuning report
│   │   ├── RELEASE_MANIFEST.md      # Commit SHA, SHA-256 checksums, changed files & git log snapshot
│   │   ├── SHA256SUMS               # Core delivery checksums (`sha256sum -c releases/v6.1/SHA256SUMS`)
│   │   └── diff_from_v6.0.patch     # Unified code diff vs v6.0 for offline review/patching
│   ├── v6.0/
│   │   ├── REPORT.md                # Full v6.0 dataflow overlap, 32-core scaling & pipelined IR delivery report
│   │   ├── RELEASE_MANIFEST.md      # Commit SHA, SHA-256 checksums, changed files & git log snapshot
│   │   ├── SHA256SUMS               # Core delivery checksums (`sha256sum -c releases/v6.0/SHA256SUMS`)
│   │   └── diff_from_v5.2.patch     # Unified code diff vs v5.2 for offline review/patching
│   ├── v5.2/                        # v5.2 delivery bundle
│   ├── v5.1/                        # v5.1 delivery bundle
│   ├── v5.0/                        # v5.0 delivery bundle
│   ├── v4.0/                        # v4.0 delivery bundle
│   └── v3.1/                        # v3.1 acceptance bundle
├── bench/                           # Portable CLI benchmark suites (zero hardcoded paths)
│   ├── benchmark_v5_dual.cpp        # Pure BackSolve dual-metric benchmark (steady + re-Factorize 1st solve + det)
│   ├── benchmark_v6_ir.cpp          # Interleaved Solve+IR benchmark (Native IR vs v5.2 IR vs v6.0 Pipelined IR)
│   ├── ir_shim.cpp                  # Isolated -fvisibility=hidden C shim for cross-version IR A/B
│   ├── run_v5_bench.py              # Multi-matrix orchestrator ("name path" list format)
│   └── mtx_reader.hpp               # Symmetric MatrixMarket (.mtx / .mtx.gz) upper-CSR reader
├── tests/
│   └── test_v6_unit_ir.cpp          # Full unit, multi-NUMA policy, HybridGate/WorkDeque, IR, 3.7.3 hook & rollback tests
├── docs/
│   └── EXPERIMENT_LOG.md            # Cumulative experiment, X-ray profiling, ablation & architecture decision log
├── logs/                            # Raw benchmark CSV archives grouped by version
│   ├── v3.1/ .. v5.2/
│   └── v6.0/                        # 3-node exclusive EPYC 9T24 full A/B CSV archive
├── scripts/
│   └── make_release_bundle.sh       # Generates RELEASE_MANIFEST.md + diff patch + SHA256SUMS + VERSION
└── archive/                         # Legacy v3/v4 test & profiling scripts (retained for traceability)
```

> **Internal Offline ZIP Integration (No GitHub / `.git` Required)**:
> - Check current package version: `cat VERSION`
> - Sync core headers (`src/platform_arch.hpp`, `src/simd_kernels.hpp`, `src/solve_plan.hpp`, `src/iter_refine.hpp`) and verify integrity offline via `sha256sum -c releases/v6.0/SHA256SUMS`.
> - Inspect full commit history, tags, and line-by-line changes offline via `releases/GIT_HISTORY.md`, `releases/v6.0/RELEASE_MANIFEST.md`, `releases/v6.0/diff_from_v5.2.patch`, and `releases/v6.0/REPORT.md`.

---

## Build Instructions (Strict C++17, Zero Warnings, Zero `memset`)

```bash
# Build external .so (verified zero-warning under both -O2 internal baseline and -O3)
NCS_ROOT=/path/to/NCSolver OPT_LEVEL=O2 ./build.sh
NCS_ROOT=/path/to/NCSolver OPT_LEVEL=O3 ./build.sh

# Build portable Pure BackSolve dual-metric benchmark
mpicxx -std=c++17 -O3 -fopenmp -pthread \
    -Iinclude -Ibench -I"${NCS_ROOT}/include" \
    bench/benchmark_v5_dual.cpp \
    -L"${NCS_ROOT}/lib" -Wl,-rpath,"${NCS_ROOT}/lib" \
    -lNCSolver -ldl -lz -o bench/benchmark_v5_dual

# Build portable Solve + Iterative Refinement A/B benchmark & unit test suite
mpicxx -std=c++17 -O3 -fopenmp -Wall -Wextra -Werror -pthread \
    -Iinclude -Ibench -I"${NCS_ROOT}/include" \
    bench/benchmark_v6_ir.cpp \
    -L"${NCS_ROOT}/lib" -Wl,-rpath,"${NCS_ROOT}/lib" \
    -lNCSolver -ldl -lz -o bench/benchmark_v6_ir

mpicxx -std=c++17 -O3 -fopenmp -Wall -Wextra -Werror -pthread \
    -Iinclude -Isrc -Ibench -I"${NCS_ROOT}/include" \
    tests/test_v6_unit_ir.cpp \
    -L"${NCS_ROOT}/lib" -Wl,-rpath,"${NCS_ROOT}/lib" \
    -lNCSolver -ldl -lz -o tests/test_v6_unit_ir
```

### Runtime Environment Controls
- `NCS_LDL_BACKSOLVE_ISA=auto|avx512|avx2|sve|neon|scalar`: Runtime SIMD backend override (default `auto`).
- `NCS_LDL_BACKSOLVE_AFFINITY=auto|off|spread|local|numa`: Thread affinity policy (default `auto` — unconstrained on uniform 2-NUMA hosts like 2-socket Xeon; socket-local / page-weighted contiguous placement on hierarchical 4+ NUMA hosts with `maxDist >= 25`; full physical-core L3-domain contiguous placement on 1-NUMA multi-CCD up to `T <= totalPhysCores`).
- `NCS_LDL_BACKSOLVE_DETERMINISTIC=0|1`: Enable bit-exact deterministic parallel Solve & Iterative Refinement (`memcmp == 0`).
- `NCS_LDL_BACKSOLVE_TOP_THREADS=<K>`: Optional manual override for single-RHS top-tree thread budget `Ttop` (default `0` = automatic Roofline L3-domain budget).
- `NCS_LDL_BACKSOLVE_REFINE_STEPS=<K>`: Optional opt-in iterative refinement step cap when invoked via NCSolver 3.7.3+ `ncs_ldl_external_backsolve` with `ctx->hasMatrix != 0` (default `0` = pure BackSolve).

---

## Run Benchmarks & Tests

```bash
# Pure BackSolve matrix list ("name path" format)
python3 bench/run_v5_bench.py --bin ./bench/benchmark_v5_dual --so ./libncs_ext_backsolve.so \
    --matrix_list /path/to/matrices.txt --threads 16 --nrhs 1 --rounds 7 --refac_rounds 1 \
    --out logs/v6.0/custom_run.csv

# Unit, Multi-NUMA policy, HybridGate/WorkDeque, Pipelined IR, 3.7.3 hook & Rollback verification
./tests/test_v6_unit_ir --list /path/to/matrices.txt --so ./libncs_ext_backsolve.so
```

---

## Version Milestones

| Version | Delivery Bundle | Key Highlights & Exclusive Benchmark Speedup |
|---|---|---|
| `v3.1-baseline` | `releases/v3.1/` | 4.08x (8t) / 4.30x (16t) / 4.49x (32t) on 30 matrices |
| `v4.0` | `releases/v4.0/` | BackSolve 3.87x–4.07x (`nRhs=1`); Solve+IR 3.49x–3.90x |
| `v5.0` | `releases/v5.0/` | C++17 zero-warning, `SymbolicPlan` reuse (97.1% retention), multi-RHS 20%–28% faster vs `v4.0` |
| `v5.1` | `releases/v5.1/` | Multi-NUMA & single-RHS regression fixes, 128-row pure-reg AVX-512, unpredicated SVE, zero `memset` |
| `v5.2` | `releases/v5.2/` | L1-tiled 8-col col-outer `L21` across 5 ISAs, STLF-free `L21^T`, ARM64 `isb` + 4-NUMA placement; 17-mat 16t: **3.71x** |
| **`v6.0`** | **`releases/v6.0/`** | **Single-RHS Dataflow & Pipelined IR Architecture**: Barrier-free `TopMacroChainDag`, Priority-Split/Lookahead overlap, Roofline L3 elastic `Ttop` + `HybridGate`, Zero-Atomic Cache-Resident SpMV (`mouse_gene` SpMV 45x+), Separator-Theorem Subtree-Pipelined Solve+IR, 3.7.3 `ctx->hasMatrix` SFINAE hook. Exclusive 3-node EPYC 9T24: Core-19 `16t` **3.85x** (`+2.25%` vs `v5.2`, `Cube_Coup_dt6 +21.1%`, `nlpkkt80 +17.2%`); `32t` **`3.62x` (+12.30% vs `v5.2`)** & `32t det=1` **`3.35x` (+18.91%)**; Solve+IR 10-mat 10/10 sweeps: `16t det=0` **5.69x** (**+23.4%** vs `v5.2`), `16t det=1` **5.86x** (**+49.7%**), `32t det=0` **5.97x** (**+75.4%**), `32t det=1` **5.25x** (**+99.4%**) |
