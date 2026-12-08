#!/usr/bin/env python3
"""Portable multi-matrix dual-metric benchmark orchestrator (v5.0).
Spawns one child process per matrix to isolate libNCSolver internal state.
Supports the standard 'name path' matrix list format (zero hardcoded paths).
"""
import argparse
import math
import os
import subprocess
import sys


def parse_matrix_list(path):
    items = []
    with open(path, "r", encoding="utf-8") as fp:
        for line in fp:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if len(parts) == 1:
                p = parts[0]
                name = os.path.splitext(os.path.basename(p))[0]
                items.append((name, p))
            else:
                items.append((parts[0], parts[1]))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True, help="Path to benchmark_v5_dual binary")
    ap.add_argument("--so", required=True, help="Path to libncs_ext_backsolve.so")
    ap.add_argument("--matrix_list", required=True, help="File with 'name path' lines")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--nrhs", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--refac_rounds", type=int, default=3)
    ap.add_argument("--det", type=int, default=0)
    ap.add_argument("--out", required=True, help="Output CSV path")
    args = ap.parse_args()

    matrices = parse_matrix_list(args.matrix_list)
    if not matrices:
        print("[ERROR] Empty matrix list", file=sys.stderr)
        sys.exit(1)

    header = (
        "name,n,nnz_upper,threads,nrhs,det,"
        "native_steady_ms,ext_steady_ms,speedup_steady,"
        "native_refac1_ms,ext_refac1_ms,speedup_refac1,"
        "native_relres,ext_relres,det_bit_exact\n"
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    sp_steady_list = []
    sp_refac1_list = []
    with open(args.out, "w", encoding="utf-8") as out_fp:
        out_fp.write(header)
        out_fp.flush()
        for name, mpath in matrices:
            cmd = [
                args.bin,
                "--matrix", mpath,
                "--name", name,
                "--so", args.so,
                "--threads", str(args.threads),
                "--nrhs", str(args.nrhs),
                "--rounds", str(args.rounds),
                "--refac_rounds", str(args.refac_rounds),
                "--det", str(args.det),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                print(f"[FAIL] {name}: rc={proc.returncode} err={proc.stderr.strip()}", file=sys.stderr)
                continue
            lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            if not lines:
                print(f"[FAIL] {name}: empty output", file=sys.stderr)
                continue
            row = lines[-1]
            out_fp.write(row + "\n")
            out_fp.flush()
            cols = row.split(",")
            try:
                sp_s = float(cols[8])
                sp_r = float(cols[11])
                if sp_s > 0:
                    sp_steady_list.append(sp_s)
                if sp_r > 0:
                    sp_refac1_list.append(sp_r)
            except Exception:
                pass
            print(row, flush=True)

    if sp_steady_list:
        gm_s = math.exp(sum(math.log(x) for x in sp_steady_list) / len(sp_steady_list))
        gm_r = math.exp(sum(math.log(x) for x in sp_refac1_list) / len(sp_refac1_list))
        print(
            f"[SUMMARY] count={len(sp_steady_list)} threads={args.threads} nrhs={args.nrhs} "
            f"det={args.det} geomean_steady={gm_s:.2f}x geomean_refac1={gm_r:.2f}x",
            flush=True,
        )


if __name__ == "__main__":
    main()
