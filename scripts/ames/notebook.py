"""Small helpers for the notebooks: where the files are, and how to show a table, a figure, or a paragraph.

The notebooks do not refit the models of phases 4 and 5 (about 35 minutes); they read what the phase scripts wrote under
outputs/ and add the analysis and the charts. Cells that fit something say so, and take seconds.
"""
import json
import os

import numpy as np
import pandas as pd
from IPython.display import Image, Markdown, display

from .config import FIGURES, METRICS, ROOT, TABLES


def path(*parts):
    """A path inside the repository, whatever the folder the notebook was started from."""
    return os.path.join(ROOT, *parts)


def metrics(name):
    """The metrics file of a phase, for example metrics("04_modeling")."""
    p = os.path.join(METRICS, name + ".json")
    if not os.path.exists(p):
        raise FileNotFoundError(f"{os.path.relpath(p, ROOT)} is missing: run python scripts/run_all.py first")
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def table(name):
    """A table written by a phase script, for example table("04_ladder_cv")."""
    return pd.read_csv(os.path.join(TABLES, name + ".csv"))


def figure(name, width=900):
    """One of the four figures of the project (PNG)."""
    return Image(filename=os.path.join(FIGURES, name + ".png"), width=width)


def say(text):
    """Show a paragraph whose numbers were computed in the cell (Markdown)."""
    display(Markdown(text))


WORDS = ["none", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]


def count(n, cap=False):
    """A count in running text: a word below 10, digits from 10 on."""
    s = WORDS[n] if 0 <= n < 10 else f"{n:,}"
    return s.capitalize() if cap else s


def show(df, formats=None, index=False):
    """Display a table as Markdown, which reads the same in Jupyter and on GitHub: text to the left, numbers to the right.
    formats maps a column to a format string or a function; other numbers get a default format."""
    d = df.reset_index() if index else df
    f = fmt(d, formats or {})

    def cell(v):
        if isinstance(v, (bool, np.bool_)):
            return "yes" if v else "no"
        if v is None or (not isinstance(v, str) and pd.isna(v)):
            return ""
        if isinstance(v, (float, np.floating)):
            return f"{v:,.0f}" if float(v).is_integer() else f"{v:,.4f}" if abs(v) < 100 else f"{v:,.1f}"
        return str(v).replace("|", "\\|").replace("\n", " ")

    right = [pd.api.types.is_numeric_dtype(d[c]) and not pd.api.types.is_bool_dtype(d[c]) for c in d.columns]
    lines = ["| " + " | ".join(str(c).replace("_", " ") for c in d.columns) + " |", "|" + "|".join("---:" if r else "---" for r in right) + "|"]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in f.itertuples(index=False, name=None)]
    display(Markdown("\n".join(lines)))


def fmt(df, formats, index=False):
    """A copy of df with the named columns formatted for reading; formats maps a column to a format string or a function."""
    out = df.copy()
    for col, f in formats.items():
        if col in out.columns:
            out[col] = out[col].map((lambda v, f=f: "" if pd.isna(v) else f.format(v)) if isinstance(f, str) else f)
    return out if index else out.reset_index(drop=True)


def interval(v, d=4, lo="lo", hi="hi"):
    """An estimate with its interval as text: -0.0143 [-0.0251, -0.0035]."""
    key = "diff" if "diff" in v else "mean"
    return f"{v[key]:.{d}f} [{v[lo]:.{d}f}, {v[hi]:.{d}f}]"
