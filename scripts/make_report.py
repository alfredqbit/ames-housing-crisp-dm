#!/usr/bin/env python3
"""Rebuild every table, the four figures, and the results summary from the stored metrics. No model is refitted.

    python scripts/make_report.py              about ten seconds
    python scripts/make_report.py --readme     also refresh the results table of README.md (between the two markers)

Useful after a change to a table or a figure, and as a check that the files under outputs/tables and outputs/figures
follow from the files under outputs/metrics. Phases 1 to 3 and 6 are quick and are simply run again; phases 4 and 5
are asked for their tables only (--reuse).
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from ames.config import ROOT, SUFFIX, TABLES                           # noqa: E402

START, END = "<!-- results:start -->", "<!-- results:end -->"


def main():
    for script, extra in (("01_business_understanding.py", []), ("02_data_understanding.py", []), ("03_data_preparation.py", []),
                          ("04_modeling.py", ["--reuse"]), ("05_evaluation.py", ["--reuse"]), ("06_deployment.py", [])):
        r = subprocess.run([sys.executable, os.path.join(HERE, script)] + extra)
        if r.returncode != 0:
            sys.exit(f"{script} failed")
    if "--readme" in sys.argv:
        readme = os.path.join(ROOT, "README.md")
        with open(readme, encoding="utf-8") as f:
            text = f.read()
        with open(os.path.join(TABLES, f"results_summary{SUFFIX}.md"), encoding="utf-8") as f:
            table = f.read()
        if START not in text or END not in text:
            sys.exit("README.md has no results markers")
        head, rest = text.split(START, 1); _, tail = rest.split(END, 1)
        with open(readme, "w", encoding="utf-8", newline="\n") as f:
            f.write(head + START + "\n" + table + END + tail)
        print("README.md: results table refreshed")


if __name__ == "__main__":
    main()
