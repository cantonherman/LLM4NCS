import csv, os, subprocess, sys, time

out_csv = "/home/lx/backsolve_refac/results_30_v3.csv"
done_counts = {}
if os.path.exists(out_csv):
    with open(out_csv) as f:
        for row in csv.DictReader(f):
            m = row["matrix"]
            done_counts[m] = done_counts.get(m, 0) + 1

rows = list(csv.reader(open("/home/lx/LDL30.csv")))[1:]
rows.sort(key=lambda r: int(r[5]))

env = os.environ.copy()
env["NCS_LICENSE_PATH"] = "/home/lx/NCS.lic"

for idx, r in enumerate(rows, 1):
    m_id = r[0]
    if done_counts.get(m_id, 0) >= 3:
        print(f"[{idx:2d}/30] SKIP {m_id} (already completed on V3)", flush=True)
        continue
    t0 = time.time()
    print(f"[{idx:2d}/30] START {m_id} (expectedFacNz={r[5]})...", flush=True)
    proc = subprocess.Popen(
        ["/home/lx/backsolve_refac/benchmark_runner", "--only", m_id, "--rounds", "10", "--append", "--out", out_csv],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    )
    for line in proc.stdout:
        if line.startswith("BENCH"):
            print("  " + line.strip(), flush=True)
    rc = proc.wait()
    dt = time.time() - t0
    print(f"[{idx:2d}/30] DONE  {m_id} rc={rc} elapsed={dt:.1f}s", flush=True)

print("=== RUNNING MULTI-RHS (nRhs=3, 17) ACCEPTANCE CHECKS ===", flush=True)
multi_csv = "/home/lx/backsolve_refac/results_multirhs_v3.csv"
if os.path.exists(multi_csv):
    os.remove(multi_csv)
for nrhs in ["3", "17"]:
    for m_id in ["2395_cond-mat-2005", "2590_fl2010", "1882_ecology1", "2282_mouse_gene", "2571_CurlCurl_2"]:
        proc = subprocess.Popen(
            ["/home/lx/backsolve_refac/benchmark_runner", "--only", m_id, "--nrhs", nrhs, "--rounds", "10", "--append", "--out", multi_csv],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
        )
        for line in proc.stdout:
            if line.startswith("BENCH"):
                print("  [MULTI] " + line.strip(), flush=True)
        proc.wait()
print("=== ALL V3 BENCHMARKS COMPLETE ===", flush=True)
