#!/usr/bin/env python3
import os
import subprocess
import sys

BENCH_DIR = os.environ.get("BENCH_DIR", "/data/lx/backsolve_bench")
SO_PATH   = os.path.join(BENCH_DIR, "libncs_ext_backsolve.so")
BIN_PATH  = os.path.join(BENCH_DIR, "benchmark_v4_suite")
LDL_CSV   = os.path.join(BENCH_DIR, "LDL30.csv")

ISA_MATRICES = [
    "mario002",
    "darcy003",
    "cond-mat-2005",
    "ca2010",
    "ecology1",
    "Spielman_k200",
    "CurlCurl_2",
    "mouse_gene",
    "Ga19As19H42",
    "CurlCurl_3",
]

# Covers "精化放大,2" matrices from LDL30.csv (perturbed pivots + ill-conditioned + large 3D FEM)
# plus representative medium/dense matrices
REFINE_MATRICES = [
    "cond-mat-2005",
    "pa2010",
    "tx2010",
    "mario002",
    "ecology1",
    "Spielman_k200",
    "CurlCurl_2",
    "mouse_gene",
    "Spielman_k300",
    "boyd2",
    "CurlCurl_3",
    "Long_Coup_dt6",
]

def run_case(args):
    env = os.environ.copy()
    env["NCS_LICENSE_PATH"] = "/data/lx/backsolve_bench/NCS.lic"
    ncs_lib = "/data/lx/backsolve_bench/ncs_lib"
    env["LD_LIBRARY_PATH"] = f"{ncs_lib}:/usr/lib/x86_64-linux-gnu/openmpi/lib:" + env.get("LD_LIBRARY_PATH", "")
    cmd = [BIN_PATH, "--so", SO_PATH, "--ldl_csv", LDL_CSV] + args
    print(">>> Running:", " ".join(cmd), flush=True)
    rc = subprocess.call(cmd, env=env)
    if rc != 0:
        print(f"[WARN] Subprocess exited with rc={rc} for {args}", flush=True)

def main():
    isa_csv_1  = os.path.join(BENCH_DIR, "v4_isa_nrhs1_worker01.csv")
    isa_csv_17 = os.path.join(BENCH_DIR, "v4_isa_nrhs17_worker01.csv")
    ref_csv_1  = os.path.join(BENCH_DIR, "v4_refine_nrhs1_worker01.csv")
    ref_csv_3  = os.path.join(BENCH_DIR, "v4_refine_nrhs3_worker01.csv")

    for p in (isa_csv_1, isa_csv_17, ref_csv_1, ref_csv_3):
        if os.path.exists(p):
            os.remove(p)

    print("=== Phase A1: Multi-ISA Benchmark (nRhs=1) ===", flush=True)
    for m in ISA_MATRICES:
        run_case(["--mode", "isa", "--only", m, "--nrhs", "1", "--rounds", "9", "--out", isa_csv_1, "--append"])

    print("=== Phase A2: Multi-ISA Benchmark (nRhs=17) ===", flush=True)
    for m in ISA_MATRICES[:8]:
        run_case(["--mode", "isa", "--only", m, "--nrhs", "17", "--rounds", "7", "--out", isa_csv_17, "--append"])

    print("=== Phase B1: Iterative Refinement Benchmark (nRhs=1) ===", flush=True)
    for m in REFINE_MATRICES:
        rds = "5" if m in ("Long_Coup_dt6", "boyd2", "CurlCurl_3", "Spielman_k300") else "9"
        run_case(["--mode", "refine", "--only", m, "--nrhs", "1", "--rounds", rds, "--out", ref_csv_1, "--append"])

    print("=== Phase B2: Multi-RHS Iterative Refinement Benchmark (nRhs=3) ===", flush=True)
    for m in ["cond-mat-2005", "pa2010", "tx2010", "ecology1", "Spielman_k200", "CurlCurl_2", "mouse_gene", "CurlCurl_3"]:
        run_case(["--mode", "refine", "--only", m, "--nrhs", "3", "--rounds", "7", "--out", ref_csv_3, "--append"])

    print("=== ALL v4 BENCHMARKS COMPLETED ===", flush=True)

if __name__ == "__main__":
    main()
