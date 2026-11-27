#!/usr/bin/env python3
"""Run the six CRISP-DM phases in order, each as its own process.

    python scripts/run_all.py                  the complete project (about 35 minutes on two cores)
    AMES_FAST=1 python scripts/run_all.py      reduced settings for a quick test (about five minutes); the numbers of a
                                               quick run are NOT the reported ones, and its files end in _fast
    python scripts/run_all.py --from 5         start at phase 5 (phases 1 to 4 must have run on this machine)
    python scripts/run_all.py --only 2         one phase

Each phase reads only the data file and the files that earlier phases wrote under outputs/, so any phase can be
rerun alone. After a complete run the script compares the new values with the reference values in
outputs/reference/ (python scripts/check_reproducibility.py). The log of the run is outputs/logs/run_all.log.
"""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from ames.config import FAST, LOGS, N_JOBS, SUFFIX                    # noqa: E402
from ames.pipeline import PHASES                                      # noqa: E402


ENV = dict(os.environ, PYTHONUTF8="1")       # the phases write their messages as UTF-8 on every operating system


def main():
    ap = argparse.ArgumentParser(description="Run the CRISP-DM phases in order.")
    ap.add_argument("--from", dest="first", type=int, default=1, choices=range(1, 7), help="first phase to run (default 1)")
    ap.add_argument("--only", type=int, choices=range(1, 7), help="run one phase")
    ap.add_argument("--no-check", action="store_true", help="skip the comparison with the reference values")
    args = ap.parse_args()
    todo = [PHASES[args.only - 1]] if args.only else PHASES[args.first - 1:]
    os.makedirs(LOGS, exist_ok=True)
    log_path = os.path.join(LOGS, f"run_all{SUFFIX}.log")
    t0 = time.time(); times = []
    with open(log_path, "w", encoding="utf-8", newline="\n") as log:
        def say(line):
            print(line, flush=True); log.write(line + "\n"); log.flush()

        say(f"run_all: {len(todo)} phase(s); {'quick test settings (AMES_FAST=1)' if FAST else 'full settings'}; {N_JOBS} worker processes; Python {sys.version.split()[0]}")
        for phase in todo:
            say(f"\n=== {phase} ===")
            t = time.time()
            proc = subprocess.Popen([sys.executable, os.path.join(HERE, phase + ".py")], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                    encoding="utf-8", errors="replace", env=ENV)
            for line in proc.stdout:
                say(line.rstrip("\n"))
            if proc.wait() != 0:
                say(f"\n{phase} failed with exit status {proc.returncode}; stopped.")
                sys.exit(proc.returncode)
            times.append((phase, time.time() - t))
        say("\n=== time ===")
        for phase, s in times:
            say(f"{phase:28s} {s:8.1f} s")
        say(f"{'total':28s} {time.time() - t0:8.1f} s")
        if not FAST and not args.no_check and len(todo) == len(PHASES):
            say("\n=== comparison with the reference values ===")
            proc = subprocess.run([sys.executable, os.path.join(HERE, "check_reproducibility.py")], capture_output=True, text=True, encoding="utf-8", errors="replace", env=ENV)
            say((proc.stdout + proc.stderr).rstrip("\n"))
            sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
