"""The four figures, drawn from the metrics files in outputs/metrics/ and the data file.

    fig_data         exploratory graphs: one anomaly and two relationships   (drawn by 02_data_understanding.py)
    fig_flow         the evaluation design as a flowchart                     (drawn by 03_data_preparation.py)
    fig_ladder       the ladder, the credit of each step, the elimination path (drawn by 05_evaluation.py)
    fig_replication  the analysis on 100 new partitions                       (drawn by 05_evaluation.py)

    python scripts/make_report.py         redraws all four, and rebuilds every table, without refitting a model

Design rules: one job per color on every figure (blue = ridge regression, orange = gradient boosting), a second
channel for identity in print (marker shape and a direct label), one y-axis per panel, thin marks, solid hairline
grids, and text in ink colors rather than series colors. The hues were checked for separation under simulated
color-vision deficiency. Every figure is 6.5 inches wide (the text width of the paper).
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from . import data
from .config import FIGURES, METRICS, OUTLIER_SQFT, SUFFIX

BLUE, ORANGE = "#257de0", "#f47230"                         # ridge regression, gradient boosting
INK, INK2, GRID, MUTED = "#191919", "#5c5c5c", "#e4e4e4", "#b5b5b5"
WIDTH = 6.5

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.2, "axes.titlesize": 7.6, "axes.labelsize": 7.2, "xtick.labelsize": 6.8, "ytick.labelsize": 6.8,
                     "legend.fontsize": 6.8, "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK,
                     "text.color": INK, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "legend.frameon": False, "pdf.fonttype": 42,
                     "savefig.dpi": 400, "figure.dpi": 150,
                     "text.hinting": "no_hinting"})     # stated here so that the drawing of text does not depend on a local matplotlibrc


def notebook_style():
    """Larger type for charts drawn inside the notebooks; the four figures of this module use the small type of a printed
    page. Call it after %matplotlib inline."""
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 10.5, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
                         "figure.dpi": 110, "savefig.dpi": 110, "savefig.bbox": "tight"})


def _save(fig, name):
    os.makedirs(FIGURES, exist_ok=True)
    fig.savefig(os.path.join(FIGURES, f"{name}{SUFFIX}.pdf"), metadata={"CreationDate": None})   # no time stamp: the same figure gives the same file
    fig.savefig(os.path.join(FIGURES, f"{name}{SUFFIX}.png"))
    plt.close(fig)


def _grid(ax, axis="y"):
    ax.grid(True, axis=axis, color=GRID, linewidth=0.6, linestyle="-"); ax.set_axisbelow(True)


def _title(ax, letter, text):
    ax.set_title(f"{letter}.  {text}", loc="left", fontweight="bold", pad=5)


def _load():
    with open(os.path.join(METRICS, f"results{SUFFIX}.json"), encoding="utf-8") as f:
        return json.load(f)


def _r(x):
    """A correlation in APA form: two decimals, no leading zero, a true minus sign."""
    return f"{x:.2f}".replace("0.", ".").replace("-", "−")


# ---------------------------------------------------------------------------------------------------- Figure 1
def fig_data(R):
    """Selected exploratory graphs: one anomaly and two relationships that shaped the feature engineering."""
    raw, X, y_price, _ = data.load()
    fig = plt.figure(figsize=(WIDTH, 1.9))
    ax_a = fig.add_axes([0.075, 0.215, 0.245, 0.640]); ax_b = fig.add_axes([0.405, 0.215, 0.235, 0.640]); ax_c = fig.add_axes([0.765, 0.250, 0.225, 0.605])

    ax = ax_a
    giant = raw["GrLivArea"] > OUTLIER_SQFT
    ax.scatter(raw.loc[~giant, "GrLivArea"], raw.loc[~giant, "SalePrice"] / 1000, s=4, color=BLUE, alpha=0.30, linewidths=0)
    ax.scatter(raw.loc[giant, "GrLivArea"], raw.loc[giant, "SalePrice"] / 1000, s=26, facecolors="none", edgecolors=INK, linewidths=0.9)
    ax.axvline(OUTLIER_SQFT, color=INK2, linewidth=0.6)
    top = raw[giant & (raw["SalePrice"] > 400000)]; low = raw[giant & (raw["SalePrice"] <= 400000)]
    ax.text(top["GrLivArea"].min() - 230, top["SalePrice"].mean() / 1000, "Ids " + ", ".join(str(i) for i in sorted(top["Id"])) + "\nin line with size", ha="right", va="center", fontsize=6.2, linespacing=1.15)
    ax.text(low["GrLivArea"].mean() + 60, low["SalePrice"].max() / 1000 + 45, "Ids " + ", ".join(str(i) for i in sorted(low["Id"])) + "\npartial sales", ha="center", va="bottom", fontsize=6.2, linespacing=1.15)
    ax.set_xlabel("Living area above ground (sq ft)"); ax.set_ylabel("Sale price ($ thousands)")
    ax.set_xlim(0, 6200); ax.set_ylim(0, 800); ax.set_xticks([0, 2000, 4000, 6000]); ax.set_xticklabels(["0", "2,000", "4,000", "6,000"])
    _grid(ax); _title(ax, "A", "Four very large houses")

    ax = ax_b
    levels = sorted(raw["OverallQual"].unique())
    groups = [raw.loc[raw["OverallQual"] == q, "SalePrice"].to_numpy() / 1000 for q in levels]
    ax.boxplot(groups, positions=levels, widths=0.55, patch_artist=True, showfliers=True,
               flierprops=dict(marker="o", markersize=1.6, markerfacecolor=MUTED, markeredgewidth=0, alpha=0.8),
               medianprops=dict(color=INK, linewidth=1.0), whiskerprops=dict(color=BLUE, linewidth=0.8), capprops=dict(color=BLUE, linewidth=0.8),
               boxprops=dict(facecolor="#cce3fd", edgecolor=BLUE, linewidth=0.8))
    ax.set_yscale("log"); ax.set_yticks([50, 100, 200, 400, 800]); ax.set_yticklabels(["50", "100", "200", "400", "800"]); ax.minorticks_off()
    ax.set_ylim(30, 900); ax.set_xticks(levels); ax.set_xticklabels([str(q) for q in levels])
    ax.set_xlabel("Overall quality rating"); ax.set_ylabel("Sale price ($ thousands, log scale)")
    _grid(ax); _title(ax, "B", "Price by quality")

    ax = ax_c
    names = R["eda"]["size_corr_names"]; C = np.array(R["eda"]["size_corr"])
    label = {"GrLivArea": "Living", "1stFlrSF": "1st floor", "2ndFlrSF": "2nd floor", "TotalBsmtSF": "Basement", "GarageArea": "Garage", "TotRmsAbvGrd": "Rooms", "TotalSF": "Total"}
    order = ["TotalSF", "GrLivArea", "1stFlrSF", "TotalBsmtSF", "TotRmsAbvGrd", "2ndFlrSF", "GarageArea"]
    idx = [names.index(n) for n in order]; C = C[np.ix_(idx, idx)]
    cmap = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#257de0"])
    m = len(order); show = np.full((m, m), np.nan)
    for i in range(m):
        for j in range(i):
            show[i, j] = C[i, j]
    ax.imshow(show, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
    for i in range(m):
        for j in range(i):
            ax.text(j, i, _r(C[i, j]), ha="center", va="center", fontsize=5.9, color="white" if abs(C[i, j]) > 0.62 else INK)
    ax.set_xticks(range(m - 1)); ax.set_xticklabels([label[n] for n in order[:-1]], rotation=45, ha="right", rotation_mode="anchor", fontsize=6.3)
    ax.set_yticks(range(1, m)); ax.set_yticklabels([label[n] for n in order[1:]], fontsize=6.3)
    ax.set_xlim(-0.5, m - 1.5); ax.set_ylim(m - 0.5, 0.5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0, pad=2)
    ax.set_title("C.  Size measures overlap", loc="left", fontweight="bold", pad=5, x=-0.42)
    _save(fig, "fig1_data")


# ---------------------------------------------------------------------------------------------------- Figure 2
def fig_flow(R):
    """The evaluation design as a flowchart: what is fitted where, and which research question each stage answers."""
    fig = plt.figure(figsize=(WIDTH, 2.1)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 34.6); ax.axis("off")
    n, nd, nh = R["split"]["n"], R["split"]["n_dev"], R["split"]["n_hold"]
    fs = 6.4; drawn = []

    def box(x, y, w, h, head, text, fc="#f4f6f9", ec=MUTED):
        ax.add_patch(FancyBboxPatch((x + 0.3, y + 0.3), w - 0.6, h - 0.6, boxstyle="round,pad=0.3,rounding_size=0.8", facecolor=fc, edgecolor=ec, linewidth=0.7))
        t1 = ax.text(x + w / 2, y + h - 1.7, head, ha="center", va="top", fontsize=fs, fontweight="bold", color=INK)
        t2 = ax.text(x + w / 2, y + h - 4.5, text, ha="center", va="top", fontsize=fs, color=INK, linespacing=1.22)
        drawn.append((x, y, w, h, t1, t2))

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=6, linewidth=0.8, color=INK2, shrinkA=0, shrinkB=0))

    top, h1 = 25.0, 9.3
    box(0.5, top, 22, h1, "Data", f"Kaggle Ames file: {n:,} sales,\n79 predictors, 2006 to 2010")
    box(26, top, 20.5, h1, "One split", "80% and 20%, by price\ndecile, seed 7255")
    box(50, top, 24.5, h1, "Development set", f"{nd:,} houses: all fitting,\ntuning, and selection")
    box(78, top, 21.5, h1, "Hold-out set", f"{nh} houses, never used\nfor fitting or selection")
    for x0, x1 in ((22.5, 26), (46.5, 50), (74.5, 78)):
        arrow(x0, top + h1 / 2, x1, top + h1 / 2)

    mid, h2 = 11.0, 11.6
    box(0.5, mid, 31, h2, "Feature ladder", "S0 original, S1 imputation,\nS2 ordinal coding, S3 creation,\nS4 log and scaling, S5 outliers", fc="#eef5fe", ec=BLUE)
    box(34.5, mid, 32, h2, "RQ1: cross-validation", "ridge and boosting; five folds, twice;\nsteps refitted in each fold and\ncredited in every order", fc="#eef5fe", ec=BLUE)
    box(69.5, mid, 30, h2, "RQ2: selection", "recursive feature elimination,\none-standard-error rule,\nnested in the same folds", fc="#eef5fe", ec=BLUE)
    arrow(62.25, top, 62.25, mid + h2)
    ax.plot([16, 62.25], [23.8, 23.8], color=INK2, linewidth=0.8); arrow(16, 23.8, 16, mid + h2)
    arrow(31.5, mid + h2 / 2, 34.5, mid + h2 / 2); arrow(66.5, mid + h2 / 2, 69.5, mid + h2 / 2)

    box(0.5, 0.3, 99, 8.9, "RQ3: do the answers replicate, reproduce, and generalize?",
        "rerun of the archived code   •   rebuild from the written report   •   100 new partitions\n"
        "train on 2006 to 2008, test on 2009 and 2010   •   whole neighborhoods held out   •   errors by kind of sale", fc="#fff3ec", ec=ORANGE)
    arrow(50.5, mid, 50.5, 9.2); arrow(84.5, mid, 84.5, 9.2)

    fig.canvas.draw(); rend = fig.canvas.get_renderer(); inv = ax.transData.inverted()
    for x, y, w, h, t1, t2 in drawn:                       # every label must lie inside its box
        for t in (t1, t2):
            bb = t.get_window_extent(rend); (x0, y0), (x1, y1) = inv.transform((bb.x0, bb.y0)), inv.transform((bb.x1, bb.y1))
            if x0 < x + 0.5 or x1 > x + w - 0.5 or y0 < y + 0.5 or y1 > y + h - 0.3:
                raise RuntimeError(f"flowchart text overflows its box: {t.get_text()[:40]!r} ({x0:.1f}..{x1:.1f} in {x}..{x + w}; {y0:.1f}..{y1:.1f} in {y}..{y + h})")
    _save(fig, "fig2_flow")


# ---------------------------------------------------------------------------------------------------- Figure 3
def fig_ladder(R):
    """RQ1 and RQ2: the change from the original features at each rung, the credit of each step by the order in which
    the steps are added, and the elimination path."""
    fig = plt.figure(figsize=(WIDTH, 2.05))
    ax_a = fig.add_axes([0.112, 0.190, 0.205, 0.685]); ax_b = fig.add_axes([0.432, 0.190, 0.252, 0.685]); ax_c = fig.add_axes([0.778, 0.190, 0.212, 0.685])
    stages = ["S1 +domain imputation", "S2 +ordinal encoding", "S3 +feature creation", "S4 +log-skew & scaling", "S5 +outlier removal"]
    rows = {(r["model"], r["stage"]): r for r in R["ladder"]}
    ticks = ["S1", "S2", "S3", "S4", "S5"]

    # A: the ladder, each rung against S0, all test houses
    ax = ax_a; ax.axhline(0, color=INK2, linewidth=0.7); lo_all, hi_all = [], []
    for model, color, marker, dx, name in (("ridge", BLUE, "o", -0.15, "Ridge"), ("hgb", ORANGE, "s", 0.15, "Boosting")):
        x = np.arange(len(stages)) + dx
        d, lo, hi = (np.array([rows[(model, st)][k] for st in stages]) for k in ("diff_vs_S0", "ci_lo", "ci_hi"))
        ax.vlines(x, lo, hi, color=color, linewidth=1.2)
        ax.plot(x, d, marker=marker, linestyle="none", markersize=4.6, color=color, markeredgecolor="white", markeredgewidth=0.7, label=name)
        lo_all.append(lo.min()); hi_all.append(hi.max())
    ax.set_xticks(range(len(stages))); ax.set_xticklabels(ticks); ax.set_xlim(-0.55, len(stages) - 0.45); _grid(ax)
    ax.set_ylim(min(lo_all) - 0.003, max(hi_all) + 0.017); ax.set_yticks([-0.04, -0.03, -0.02, -0.01, 0.0, 0.01])
    ax.set_ylabel("Change in RMSLE from S0\n(all test houses)", linespacing=1.15); ax.set_xlabel("Rung of the ladder")
    ax.legend(loc="upper left", ncol=2, handletextpad=0.0, columnspacing=0.5, borderaxespad=0.15)
    _title(ax, "A", "Each rung against S0")

    # B: the credit of each step when it is added first, in every order (Shapley value), and last; houses <= 4,000 sq ft
    ax = ax_b; ax.axhline(0, color=INK2, linewidth=0.7); lo_all, hi_all = [], []
    A = R["attribution"]; steps = A["steps"]
    series = (("ridge", "first", "Ridge, added first", "o", -0.30, BLUE, "white"), ("ridge", "shapley", "Ridge, every order", "o", -0.10, BLUE, BLUE),
              ("ridge", "last", "Ridge, added last", "D", 0.10, BLUE, "white"), ("hgb", "shapley", "Boosting, every order", "s", 0.30, ORANGE, ORANGE))
    for model, how, name, marker, dx, color, face in series:
        v = [A[model]["rmsle_regular"]["steps"][st][how] for st in steps]
        x = np.arange(len(steps)) + dx; d, lo, hi = (np.array([c[k] for c in v]) for k in ("diff", "lo", "hi"))
        ax.vlines(x, lo, hi, color=color, linewidth=1.0)
        ax.plot(x, d, marker=marker, linestyle="none", markersize=3.9 if marker != "D" else 3.5, markerfacecolor=face, markeredgecolor=color if face == "white" else "white",
                markeredgewidth=0.9 if face == "white" else 0.6, label=name)
        lo_all.append(lo.min()); hi_all.append(hi.max())
    ax.set_xticks(range(len(steps))); ax.set_xticklabels(ticks); ax.set_xlim(-0.6, len(steps) - 0.4); _grid(ax)
    ax.set_ylim(min(lo_all) - 0.0118, max(hi_all) + 0.0012); ax.set_yticks([-0.015, -0.010, -0.005, 0.0])
    ax.set_ylabel("Change credited to the step\n(test houses ≤ 4,000 sq ft)", linespacing=1.15); ax.set_xlabel("Step that the rung adds")
    ax.legend(loc="lower left", handletextpad=0.1, borderaxespad=0.15, labelspacing=0.2, fontsize=6.0)
    _title(ax, "B", "Credit of each step, by order")

    ax = ax_c
    P = R["rfe_holdout"]["path"]; k = np.array(P["n_features"]); m = np.array(P["rmse_mean"]); se = np.array(P["rmse_se"])
    o = np.argsort(k); k, m, se = k[o], m[o], se[o]
    ax.fill_between(k, m - se, m + se, color=BLUE, alpha=0.12, linewidth=0)
    ax.plot(k, m, color=BLUE, linewidth=1.5)
    k1, kb = R["rfe_holdout"]["k_1se"], R["rfe_holdout"]["k_best"]
    for kk, text, dx, dy in ((k1, f"one-SE rule: {k1}", 3, 40), (kb, f"lowest: {kb}", 6, 22)):
        yy = float(m[k == kk][0])
        ax.plot([kk], [yy], marker="o", markersize=4.8, color=INK, markeredgecolor="white", markeredgewidth=0.7, linestyle="none", zorder=5)
        ax.annotate(text, (kk, yy), xytext=(dx, dy), textcoords="offset points", ha="left", va="bottom", fontsize=6.3, color=INK,
                    arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.5, shrinkA=0, shrinkB=2.5))
    ax.set_xlabel(f"Columns kept (of {R['rfe_holdout']['p_cols']})"); ax.set_ylabel("Inner cross-validated RMSLE")
    ax.set_ylim(float(min(m - se)) - 0.002, float(min(m)) + 0.030); ax.set_xticks([0, 50, 100, 150, 200, 250]); _grid(ax)
    _title(ax, "C", "Elimination path")
    _save(fig, "fig3_ladder")


# ---------------------------------------------------------------------------------------------------- Figure 4
def fig_replication(R):
    """RQ3: what 100 new partitions say about the hold-out results of the first partition."""
    P = R["partitions"]; runs = P["runs"]
    fig = plt.figure(figsize=(WIDTH, 2.5))
    ax_top = fig.add_axes([0.07, 0.595, 0.40, 0.29]); ax_bot = fig.add_axes([0.07, 0.155, 0.40, 0.29]); ax_b = fig.add_axes([0.545, 0.155, 0.445, 0.73])

    # A: level of the hold-out error of the engineered ridge model, by whether a very large house is in the hold-out set
    v0 = np.array([r["ridge_eng"] for r in runs if r["n_giant_hold"] == 0]); v1 = np.array([r["ridge_eng"] for r in runs if r["n_giant_hold"] > 0])
    lo, hi = 0.085, max(v0.max(), v1.max()) + 0.006
    bins = np.arange(lo, hi + 0.005, 0.005)
    cv = next(r["rmsle_mean"] for r in R["ladder"] if r["model"] == "ridge" and r["stage"].startswith("S5")); a3 = P["a3"]["ridge_eng"]
    for ax, v, text in ((ax_top, v0, f"No house above 4,000 sq ft in the hold-out set ({len(v0)} partitions)"), (ax_bot, v1, f"At least one such house in the hold-out set ({len(v1)} partitions)")):
        cnt, _, _ = ax.hist(v, bins=bins, color=BLUE, edgecolor="white", linewidth=0.6)
        ax.set_xlim(lo, hi); ax.set_ylim(0, max(cnt) * 1.18); ax.set_yticks([0, 5, 10]); _grid(ax); ax.set_ylabel("Partitions")
        ax.text(0.0, 1.03, text, transform=ax.transAxes, ha="left", va="bottom", fontsize=6.5, color=INK)
        ax.axvline(cv, color=INK2, linewidth=0.7)
    ax_top.text(cv + 0.002, ax_top.get_ylim()[1] * 0.93, f"cross-validation\nestimate, {cv:.3f}", fontsize=6.2, color=INK2, ha="left", va="top", linespacing=1.15)
    ax_top.plot([a3], [0], marker="^", markersize=6.2, color=INK, markeredgecolor="white", markeredgewidth=0.7, clip_on=False, zorder=6)
    ax_top.annotate(f"first partition, {a3:.3f}", (a3, 0), xytext=(46, 22), textcoords="offset points", fontsize=6.2, ha="left", va="center",
                    arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.5, shrinkB=3.5))
    ax_top.set_xticklabels([]); ax_bot.set_xlabel("Hold-out RMSLE of the engineered ridge model")
    fig.text(0.07, 0.985, "A.  One model, 100 hold-out sets", ha="left", va="top", fontweight="bold", fontsize=7.6)

    # B: paired differences on the same hold-out sets
    rng = np.random.default_rng(7255); D = dict(P["differences"]); S_all = P["scoped"]["all"]
    D["ridge_eng_minus_origrule"] = S_all["ridge_eng_minus_origrule"]
    rows = [("ridge_eng_minus_orig", "Ridge: engineered − original", BLUE, "o"), ("ridge_eng_minus_origrule", "Ridge: engineered − original with rule", BLUE, "o"),
            ("hgb_eng_minus_orig", "Boosting: engineered − original", ORANGE, "s"),
            ("rfe_minus_full", "Ridge: selected subset − all columns", BLUE, "o"), ("hgb_minus_ridge_eng", "Engineered: boosting − ridge", MUTED, "D")]
    ax_b.axvline(0, color=INK2, linewidth=0.7)
    allv = np.concatenate([D[k]["values"] for k, *_ in rows]); x0, x1 = float(allv.min()) - 0.004, float(allv.max()) + 0.006
    for i, (key, lab, color, marker) in enumerate(rows):
        yv = len(rows) - 1 - i; v = np.array(D[key]["values"])
        ax_b.scatter(v, yv + rng.uniform(-0.15, 0.15, len(v)), s=5.5, color=color, alpha=0.6, linewidths=0, marker=marker)
        ax_b.plot([np.mean(v)] * 2, [yv - 0.24, yv + 0.24], color=INK, linewidth=1.3, solid_capstyle="butt")
        ax_b.plot([D[key]["a3"]], [yv - 0.31], marker="^", markersize=4.4, color=INK, markeredgecolor="white", markeredgewidth=0.6, linestyle="none")
        ax_b.text(x0 + 0.0008, yv + 0.30, lab, ha="left", va="bottom", fontsize=6.3, color=INK)
        ax_b.text(x1 - 0.0008, yv + 0.30, f"{D[key]['n_below_zero']} of {len(v)} below zero", ha="right", va="bottom", fontsize=6.0, color=INK2)
    ax_b.set_yticks([]); ax_b.spines["left"].set_visible(False)
    ax_b.set_ylim(-0.60, len(rows) - 0.30); ax_b.set_xlim(x0, x1); ax_b.set_xlabel("Difference in hold-out RMSLE"); _grid(ax_b, "x")
    ax_b.plot([x0 + 0.0030] * 2, [-0.50, -0.38], color=INK, linewidth=1.3, solid_capstyle="butt")
    ax_b.text(x0 + 0.0042, -0.44, "mean of 100", ha="left", va="center", fontsize=6.2, color=INK2)
    ax_b.plot([x0 + 0.0270], [-0.44], marker="^", markersize=4.8, color=INK, markeredgecolor="white", markeredgewidth=0.6, linestyle="none")
    ax_b.text(x0 + 0.0287, -0.44, "first partition", ha="left", va="center", fontsize=6.2, color=INK2)
    fig.text(0.545, 0.985, "B.  Paired differences on the same hold-out sets", ha="left", va="top", fontweight="bold", fontsize=7.6)
    _save(fig, "fig4_replication")


def make_all():
    R = _load()
    fig_data(R); fig_flow(R); fig_ladder(R); fig_replication(R)


if __name__ == "__main__":
    make_all()
