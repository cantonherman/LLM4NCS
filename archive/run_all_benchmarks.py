import csv, math, os, subprocess, sys, time

out_csv = "/home/lx/backsolve_refac/results_30_final.csv"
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
        print(f"[{idx:2d}/30] SKIP {m_id} (already completed)", flush=True)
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
