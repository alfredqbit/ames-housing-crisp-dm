"""Run kernel_sensitivity.py under several OpenBLAS kernels and thread counts and collect the results. Each run is a
separate process, because the kernel is chosen when the library loads.

    python scripts/experiments/run_kernel_sensitivity.py [OUTPUT.json]      about three minutes

Without an argument the results go to outputs/metrics/replication/kernel_sensitivity.json, the record that
scripts/05_evaluation.py copies into results.json. Needs an x86-64 OpenBLAS build of NumPy (the wheels from PyPI).

OPENBLAS_CORETYPE selects the processor-specific kernel of a DYNAMIC_ARCH build of OpenBLAS; a kernel that the
processor cannot execute is skipped. Other linear algebra libraries (MKL, Accelerate) ignore both variables.

Unlike the phase scripts, this experiment does NOT limit the library to one thread: the thread count is what it varies.
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "outputs", "metrics", "replication", "kernel_sensitivity.json")
RUNS = [("auto", "1"), ("auto", "2"), ("Haswell", "1"), ("Haswell", "2"), ("Zen", "1"), ("SkylakeX", "1"), ("Sandybridge", "1"), ("Nehalem", "1"), ("Core2", "1")]
out = []
for kernel, threads in RUNS:
    env = dict(os.environ, OPENBLAS_NUM_THREADS=threads, OMP_NUM_THREADS="1")
    env.pop("OPENBLAS_CORETYPE", None)
    if kernel != "auto":
        env["OPENBLAS_CORETYPE"] = kernel
    try:
        r = subprocess.run([sys.executable, os.path.join(HERE, "kernel_sensitivity.py")], env=env, capture_output=True, text=True, timeout=600)
        rec = json.loads(r.stdout.strip().splitlines()[-1]); rec["status"] = "ok"
    except Exception as e:                                   # a kernel that this processor cannot run
        rec = {"kernel": kernel, "threads": threads, "status": f"failed: {type(e).__name__}"}
    rec["kernel"], rec["threads"] = kernel, int(threads)
    out.append(rec); print(rec, flush=True)
ok = [r for r in out if r["status"] == "ok"]
summary = {"runs": out, "n_runs": len(out), "n_ok": len(ok)}
for k in ("ridge_S0", "ridge_S3", "ridge_S5"):
    v = [r[k] for r in ok]
    summary[k] = {"min": min(v), "max": max(v), "range": max(v) - min(v), "n_distinct": len(set(v)), "n_distinct_4dp": len({round(x, 4) for x in v})}
with open(OUT, "w", encoding="utf-8", newline="\n") as f:
    json.dump(summary, f, indent=1)
print({k: summary[k] for k in ("ridge_S0", "ridge_S3", "ridge_S5")})
