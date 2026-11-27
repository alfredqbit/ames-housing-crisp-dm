#!/usr/bin/env python3
"""CRISP-DM phase 5: Evaluation.

Tests of the modeling results beyond the cross-validation that produced them. The hold-out set (292 houses) is read
here for the first time; it is scored and never used for fitting or selection.

    hold-out      the original and the engineered features, both learners; the selected subset
    controls      preprocessing and selection fitted once on all development rows (what leakage would have reported);
                  prices shuffled among houses (no pipeline may predict them)
    diagnostics   effective parameters, near-duplicate columns, coefficient shares, permutation importance
    RQ3           replicability: the stored record of the rerun of the archived study (scripts/legacy)
                  reproducibility: the rebuild's split against the original split; 100 new partitions
                  generalizability: later years, neighborhoods held out whole, kinds of sale; power of one hold-out set

    python scripts/05_evaluation.py            about 23 minutes on two cores (AMES_FAST=1: about two minutes)
    python scripts/05_evaluation.py --reuse    rebuild the tables and figures from the stored metrics

Needs outputs/cache/04_modeling.joblib (run 04_modeling.py first). Writes outputs/metrics/05_evaluation.json,
outputs/metrics/predictions.npz (per-house predictions), outputs/metrics/results.json (all phases merged),
outputs/tables/05_*.csv, and Figures 3 and 4.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np                                                    # noqa: E402
from threadpoolctl import threadpool_limits                           # noqa: E402

from ames import evaluation, modeling, pipeline                       # noqa: E402
from ames.config import METRICS, N_PARTITIONS, SUFFIX                 # noqa: E402
from ames.pipeline import log                                         # noqa: E402

NAME = "05_evaluation"
REPLICATION = os.path.join(METRICS, "replication")                    # records of the rerun of the archived study (see scripts/legacy)


def compute():
    with threadpool_limits(limits=1):
        c = pipeline.load_context()
        state = pipeline.load_state("04_modeling"); res, rfe_rec = state["res"], state["rfe_rec"]
        out = {}
        hold, hold_diffs, hold_pred, worst = evaluation.holdout(c.X_dev, c.y_dev, c.X_hold, c.y_hold)
        worst["Id"] = int(c.raw.iloc[c.idx_hold[worst["position"]]]["Id"])
        out["holdout"] = hold; out["holdout_diffs"] = hold_diffs; out["holdout_worst"] = worst
        log("hold-out evaluation done")
        rfe_hold, (M_tr, y_tr, M_te, names, sel, sub) = evaluation.rfe_holdout(c.X_dev, c.y_dev, c.X_hold, c.y_hold)
        out["rfe_holdout"] = rfe_hold
        log("selection on the development set, scored on the hold-out set, done")
        out["leak_controls"] = evaluation.leak_controls(c.X_dev, c.y_dev, c.folds, rfe_rec)
        out["negative_control"] = evaluation.negative_control(c.X_dev, c.y_dev, c.folds)
        log("controls (steps fitted outside the folds; shuffled prices) done")
        out["collinearity"] = evaluation.collinearity(M_tr, names, sel["alpha_full"])
        out["importance"] = evaluation.importance(M_tr, y_tr, M_te, c.y_hold, names, sel["full_model"])
        log("related-feature diagnostics done")
        out["power"] = evaluation.power(res, c.X_dev, c.y_dev, n_hold=len(c.idx_hold))
        out["segments"] = evaluation.segments(res, c.X_dev, c.y_dev)
        log("power and errors by segment done")
        out["partitions"] = evaluation.partitions(c.X, c.y_price, c.y)
        log(f"RQ3 replication over {N_PARTITIONS} partitions done")
        out["temporal"] = evaluation.temporal(c.X, c.y)
        log("RQ3 split by year of sale done")
        out["grouped"] = evaluation.grouped(c.X, c.y)
        log("RQ3 folds by neighborhood done")
        out["split_comparison"] = evaluation.split_comparison(c.X, c.y_price, c.raw)
        # Records computed separately (each rerun of the archived study takes about 20 minutes): see scripts/legacy and scripts/experiments
        for key, name in (("a3_rerun", "a3_rerun_summary.json"), ("kernel_sensitivity", "kernel_sensitivity.json")):
            path = os.path.join(REPLICATION, name)
            if os.path.exists(path):
                with open(path, encoding="utf-8") as f:
                    out[key] = json.load(f)
        n = len(c.y_dev)
        np.savez_compressed(os.path.join(METRICS, f"predictions{SUFFIX}.npz"),
                            idx_dev=c.idx_dev, idx_hold=c.idx_hold, y_dev=c.y_dev, y_hold=c.y_hold,
                            oof_ridge_orig=modeling.oof(res[("ridge", "S0 original")], n), oof_ridge_eng=modeling.oof(res[("ridge", "S5 +outlier removal")], n),
                            oof_hgb_orig=modeling.oof(res[("hgb", "S0 original")], n), oof_hgb_eng=modeling.oof(res[("hgb", "S5 +outlier removal")], n),
                            oof1_ridge_orig=modeling.oof(res[("ridge", "S0 original")], n, first_repeat_only=True), oof1_ridge_eng=modeling.oof(res[("ridge", "S5 +outlier removal")], n, first_repeat_only=True),
                            oof1_hgb_orig=modeling.oof(res[("hgb", "S0 original")], n, first_repeat_only=True), oof1_hgb_eng=modeling.oof(res[("hgb", "S5 +outlier removal")], n, first_repeat_only=True),
                            hold_ridge_orig=hold_pred[("ridge", "original")], hold_ridge_eng=hold_pred[("ridge", "engineered")],
                            hold_hgb_orig=hold_pred[("hgb", "original")], hold_hgb_eng=hold_pred[("hgb", "engineered")])
    log("wrote " + os.path.relpath(pipeline.write_metrics(NAME, out)))


def report():
    """Merge the phase files into results.json, then build the tables and Figures 3 and 4 from the stored metrics."""
    path, missing = pipeline.write_results()
    log("wrote " + os.path.relpath(path) + (f" (phases not run yet: {missing})" if missing else ""))
    M = pipeline.read_metrics(NAME)
    H = M["holdout"]; D = M["holdout_diffs"]; RH = M["rfe_holdout"]
    names = (("ridge | original", "ridge regression, original features"), ("ridge | engineered", "ridge regression, engineered features"),
             ("hgb | original", "gradient boosting, original features"), ("hgb | engineered", "gradient boosting, engineered features"))
    rows = [{"model": label, "rmsle": H[k]["rmsle"], "mae_usd": H[k]["mae_usd"], "within_10_percent": H[k]["within_10pct"], "r2_log": H[k]["r2_log"]} for k, label in names]
    rows.insert(2, {"model": f"ridge regression, selected subset ({RH['k_1se']} columns)", "rmsle": RH["sub"]["rmsle"], "mae_usd": RH["sub"]["mae_usd"],
                    "within_10_percent": RH["sub"]["within_10pct"], "r2_log": RH["sub"]["r2_log"]})
    pipeline.table("05_holdout", rows)
    diffs = (("ridge regression: engineered minus original features", D["ridge_eng_minus_orig"]), ("gradient boosting: engineered minus original features", D["hgb_eng_minus_orig"]),
             ("engineered features: gradient boosting minus ridge regression", D["hgb_minus_ridge_eng"]), ("ridge regression: selected subset minus all columns", RH["diff"]))
    pipeline.table("05_holdout_differences", [{"difference_in_rmsle": label, "estimate": v["diff"], "ci_lo": v["lo"], "ci_hi": v["hi"]} for label, v in diffs])
    P = M["partitions"]
    pipeline.table("05_partitions", [{"seed": r["seed"], "houses_above_4000_sqft_in_holdout": r["n_giant_hold"], "ridge_original": r["ridge_orig"], "ridge_original_with_rule": r["ridge_origrule"],
                                     "ridge_engineered": r["ridge_eng"], "ridge_selected_subset": r["rfe"], "columns_kept": r["rfe_k"], "boosting_original": r["hgb_orig"],
                                     "boosting_engineered": r["hgb_eng"], "ridge_engineered_le4000": r["ridge_eng_regular"], "boosting_engineered_le4000": r["hgb_eng_regular"]} for r in P["runs"]])
    T, G, S = M["temporal"], M["grouped"], M["segments"]
    rows = []
    for m, lab in (("ridge_eng", "ridge regression, engineered features"), ("hgb_eng", "gradient boosting, engineered features")):
        rows.append({"test": "later years (train 2006 to 2008, test 2009 and 2010)", "model": lab, "rmsle": T["by_time"][m]["rmsle_regular"], "reference": "mean of matched random splits",
                     "reference_rmsle": T["reference"][m]["regular"]["mean"], "ratio": T["reference"][m]["regular"]["ratio_time_to_mean"],
                     "reference_runs_at_or_above": T["reference"][m]["regular"]["n_at_or_above_time"], "reference_runs": T["n_ref"]})
        rows.append({"test": "neighborhoods held out whole", "model": lab, "rmsle": G[m]["regular"]["by_neighborhood"]["mean"], "reference": "random folds of the same size",
                     "reference_rmsle": G[m]["regular"]["random"]["mean"], "ratio": G[m]["regular"]["ratio_of_means"], "reference_runs_at_or_above": None, "reference_runs": G["n_rep"]})
        rows.append({"test": "sales that are not normal", "model": lab, "rmsle": S[m]["other_sale_regular"]["rmsle"], "reference": "normal sales",
                     "reference_rmsle": S[m]["normal_sale_regular"]["rmsle"], "ratio": S["ratio_other_to_normal_regular"][m], "reference_runs_at_or_above": None, "reference_runs": None})
    pipeline.table("05_generalization_le4000", rows)
    L, N = M["leak_controls"], M["negative_control"]
    pipeline.table("05_controls", [
        {"control": "selection made once on all development rows, then scored by the folds", "nested_rmsle": L["selection"]["nested"], "leaky_rmsle": L["selection"]["leaky"],
         "leaky_minus_nested": L["selection"]["diff"]["diff"], "ci_lo": L["selection"]["diff"]["lo"], "ci_hi": L["selection"]["diff"]["hi"],
         "reading": "a leak in selection flatters the subset" if L["selection"]["diff"]["hi"] < 0 else "no detectable effect"},
        {"control": "preprocessing fitted once on all development rows, then scored by the folds", "nested_rmsle": L["preprocessing"]["nested"], "leaky_rmsle": L["preprocessing"]["leaky"],
         "leaky_minus_nested": L["preprocessing"]["diff"]["diff"], "ci_lo": L["preprocessing"]["diff"]["lo"], "ci_hi": L["preprocessing"]["diff"]["hi"],
         "reading": "no detectable effect" if L["preprocessing"]["diff"]["lo"] < 0 < L["preprocessing"]["diff"]["hi"] else "a leak in preprocessing changes the error"},
        {"control": "prices shuffled among the houses (negative control)", "nested_rmsle": None, "leaky_rmsle": None, "leaky_minus_nested": None, "ci_lo": None, "ci_hi": None,
         "reading": f"{N['n_intervals_below_zero']} of {N['n_comparisons']} intervals put a pipeline below the mean predictor"}])
    if missing:
        log("tables written; the figures, the results summary, and the assessment need all of phases 1 to 5")
        return
    import matplotlib
    matplotlib.use("Agg")
    from ames import figures, report as rep
    R = pipeline.read_metrics("results")
    figures.fig_ladder(R); figures.fig_replication(R)
    pipeline.table("05_success_criteria_assessment", rep.criteria(R))  # the rules of phase 1 applied to the results
    with open(os.path.join(pipeline.TABLES, f"results_summary{SUFFIX}.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(rep.summary_markdown(R))
    log("wrote outputs/figures/fig3_ladder and fig4_replication, outputs/tables/05_*.csv, and outputs/tables/results_summary.md")


if __name__ == "__main__":
    if "--reuse" not in sys.argv:
        compute()
    report()
