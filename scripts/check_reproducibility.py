#!/usr/bin/env python3
"""Compare the results of a run with the reference values, value by value.

    python scripts/check_reproducibility.py              after python scripts/run_all.py
    python scripts/check_reproducibility.py --strict     exit with an error unless every value is identical
    python scripts/check_reproducibility.py --list 20    list the 20 largest differences (default 5)

Reference: outputs/reference/results.json and predictions.npz, the values reported in the paper, frozen.
Run:       outputs/metrics/results.json and predictions.npz, rewritten by every complete run.

The script compares every leaf of the two JSON trees (about 13,000 values), every per-house prediction, the headline
values as the README prints them, and the verdicts on the success criteria. It does not compare the description of
the machine ("environment") or the number of worker processes, which do not affect the results.

It ends with one of three results.

    IDENTICAL    Every value equals the reference value. Expected with the package versions of requirements.txt on a
                 processor for which the linear algebra library selects the same kernel as on the reference machine.
    REPRODUCED   Digits differ, and nothing that the project reports changes: every headline value agrees as printed
                 or within one unit of its last printed digit, and every success criterion gets the same verdict.
                 Expected on a processor with another kernel (for example a processor without AVX-512), because the
                 rungs of the ladder that fit ridge regression to unscaled columns are numerically sensitive: floating-
                 point sums depend on the order of the additions. This is the effect that the project itself measures
                 (outputs/metrics/replication/kernel_sensitivity.json).
    DIFFERENT    A headline value or a verdict changed. Something other than rounding is going on: another version of
                 a package, another data file, or a change to the code.

The exit status is 0 for IDENTICAL and REPRODUCED and 1 for DIFFERENT (with --strict, 0 only for IDENTICAL).
"""
import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np                                                    # noqa: E402

from ames import report                                               # noqa: E402
from ames.config import METRICS, OUTPUTS                              # noqa: E402

REFERENCE = os.path.join(OUTPUTS, "reference")
SKIP = ("/environment", "/meta/n_jobs")
VERSIONS = ("python", "numpy", "pandas", "scipy", "scikit_learn")


def leaves(o, path=""):
    if isinstance(o, dict):
        for k in o:
            yield from leaves(o[k], f"{path}/{k}")
    elif isinstance(o, list):
        for j, v in enumerate(o):
            yield from leaves(v, f"{path}[{j}]")
    else:
        yield path, o


def compare(ref, run):
    a = {k: v for k, v in leaves(ref) if not k.startswith(SKIP)}
    b = {k: v for k, v in leaves(run) if not k.startswith(SKIP)}
    out = {"only_reference": sorted(set(a) - set(b)), "only_run": sorted(set(b) - set(a)), "identical": 0, "numeric_different": [], "other_different": []}
    for k in sorted(set(a) & set(b)):
        x, y = a[k], b[k]
        num = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (x, y))
        if x == y or (num and isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y)):
            out["identical"] += 1
        elif num:
            out["numeric_different"].append((abs(x - y) / max(abs(x), abs(y)), k, x, y))
        else:
            out["other_different"].append((k, x, y))
    out["numeric_different"].sort(reverse=True)
    return out


def kernels(env):
    return sorted({str(d.get("architecture")) for d in env.get("thread_pools_inside_limit", []) if d.get("internal_api") == "openblas"}) or ["not OpenBLAS"]


def main():
    ap = argparse.ArgumentParser(description="Compare a run with the reference values.")
    ap.add_argument("--strict", action="store_true", help="exit with an error unless every value is identical")
    ap.add_argument("--list", type=int, default=5, metavar="N", help="list the N largest differences (default 5)")
    args = ap.parse_args()
    paths = {"reference": os.path.join(REFERENCE, "results.json"), "run": os.path.join(METRICS, "results.json")}
    for name, p in paths.items():
        if not os.path.exists(p):
            sys.exit(f"{os.path.relpath(p)} is missing" + (": run python scripts/run_all.py first" if name == "run" else ""))
    with open(paths["reference"], encoding="utf-8") as f:
        ref = json.load(f)
    with open(paths["run"], encoding="utf-8") as f:
        run = json.load(f)

    # 1. every value of results.json
    c = compare(ref, run)
    n_diff = len(c["numeric_different"]) + len(c["other_different"])
    print(f"results.json: {c['identical'] + n_diff:,} values compared")
    print(f"  identical                                  {c['identical']:>7,}")
    rel = [d for d, *_ in c["numeric_different"]]
    for label, lo, hi in (("relative difference up to 1e-9", 0, 1e-9), ("relative difference 1e-9 to 1e-6", 1e-9, 1e-6),
                          ("relative difference 1e-6 to 1e-3", 1e-6, 1e-3), ("relative difference above 1e-3", 1e-3, math.inf)):
        k = sum(lo < d <= hi for d in rel)
        if k:
            print(f"  {label:42s} {k:>7,}")
    if c["other_different"]:
        print(f"  {'text or logical values that differ':42s} {len(c['other_different']):>7,}")
    for label, keys in (("only in the reference", c["only_reference"]), ("only in the run", c["only_run"])):
        if keys:
            print(f"  {label}: {len(keys)} (first: {keys[0]})")
    for d, k, x, y in c["numeric_different"][:args.list]:
        print(f"    {k}: reference {x!r}, run {y!r}")
    for k, x, y in c["other_different"][:args.list]:
        print(f"    {k}: reference {x!r}, run {y!r}")

    # 2. every per-house prediction
    n_pred = same_pred = 0; worst_pred = 0.0; missing_arrays = False
    pr, pn = os.path.join(REFERENCE, "predictions.npz"), os.path.join(METRICS, "predictions.npz")
    if os.path.exists(pr) and os.path.exists(pn):
        A, B = np.load(pr), np.load(pn)
        for name in A.files:
            if name not in B.files or A[name].shape != B[name].shape:
                print(f"  predictions: array {name} is missing or has another shape in the run"); missing_arrays = True
                continue
            n_pred += A[name].size; same_pred += int(np.sum(A[name] == B[name]))
            worst_pred = max(worst_pred, float(np.max(np.abs(A[name].astype(float) - B[name].astype(float)))))
        print(f"predictions.npz: {same_pred:,} of {n_pred:,} per-house values identical in {len(A.files)} arrays"
              + ("" if same_pred == n_pred else f" (largest difference {worst_pred:.2g} in log price)"))
    else:
        print("predictions.npz: not compared (file missing)"); missing_arrays = True

    # 3. what the project reports: the headline values and the verdicts on the success criteria
    H0, H1 = report.headline(ref), report.headline(run)
    grade = {k: report.agreement(H0[k], H1.get(k)) for k in H0}
    last, bad = sorted(k for k, g in grade.items() if g == "last digit"), sorted(k for k, g in grade.items() if g == "different")
    print(f"headline values: {sum(g == 'same' for g in grade.values())} of {len(H0)} agree as printed"
          + (f"; {len(last)} within one unit of the last printed digit" if last else "") + (f"; {len(bad)} DIFFERENT" if bad else ""))
    for k in (bad + last)[:max(args.list, len(bad))]:
        print(f"    {k}: reference {H0[k]}, run {H1.get(k)}".replace(report.MINUS, "-"))
    V0 = {r["id"]: r["verdict"] for r in report.criteria(ref)}; V1 = {r["id"]: r["verdict"] for r in report.criteria(run)}
    changed = sorted(k for k in V0 if V0[k] != V1.get(k))
    print(f"success criteria: {len(V0) - len(changed)} of {len(V0)} verdicts unchanged" + (f"; CHANGED: {', '.join(changed)}" if changed else ""))

    # 4. the environment, which explains a difference in digits
    env0, env1 = ref.get("environment", {}), run.get("environment", {})
    other = [f"{k} {env1.get(k)} (reference {env0.get(k)})" for k in VERSIONS if env0.get(k) != env1.get(k)]
    print("package versions: " + ("as in the reference" if not other else "DIFFERENT: " + ", ".join(other)))
    k0, k1 = kernels(env0), kernels(env1)
    print(f"linear algebra kernel: {', '.join(k1)}" + (" (as in the reference)" if k0 == k1 else f"; the reference used {', '.join(k0)}"))

    identical = not n_diff and not c["only_reference"] and not c["only_run"] and same_pred == n_pred and not missing_arrays
    if identical:
        print("RESULT: IDENTICAL. Every value of the run equals the reference value.")
        sys.exit(0)
    structural = bool(c["only_reference"] or c["only_run"] or missing_arrays)
    if bad or changed or structural:
        print("RESULT: DIFFERENT. A value that the project reports, or a verdict, is not the reference one. Check the package versions, the data file, and the code.")
        sys.exit(1)
    print("RESULT: REPRODUCED. Digits differ" + (" (another kernel of the linear algebra library)" if k0 != k1 else "")
          + "; every headline value agrees as printed or within one unit of its last printed digit, and every verdict is unchanged.")
    sys.exit(1 if args.strict else 0)


if __name__ == "__main__":
    main()
