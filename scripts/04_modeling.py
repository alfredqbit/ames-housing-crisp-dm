#!/usr/bin/env python3
"""CRISP-DM phase 4: Modeling.

Everything here is estimated by repeated 5-fold cross-validation on the development set (1,168 houses). The hold-out
set is not read. Every preprocessing step sits inside the pipeline, so it is refitted on the training rows of every
fold.

    RQ1  the feature ladder S0 to S5 for ridge regression and gradient boosting, each rung against S0 and
         against the rung before it, with corrected intervals
         the credit of each step in every order: all 32 combinations of the five steps, both learners
         sensitivity: gradient boosting at 12 settings
    RQ2  recursive feature elimination nested in the same folds, against the full engineered model

    python scripts/04_modeling.py            about 11 minutes on two cores (AMES_FAST=1: under three minutes)
    python scripts/04_modeling.py --reuse    rebuild the tables from the stored metrics without refitting

Writes outputs/metrics/04_modeling.json, outputs/tables/04_*.csv, and outputs/cache/04_modeling.joblib (the per-fold
predictions and the selections of every fold, which phase 5 needs).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np                                                    # noqa: E402
from threadpoolctl import threadpool_limits                           # noqa: E402

from ames import modeling, pipeline                                   # noqa: E402
from ames.pipeline import log                                         # noqa: E402

NAME = "04_modeling"
RUNGS = ["S0 original", "S1 +domain imputation", "S2 +ordinal encoding", "S3 +feature creation", "S4 +log-skew & scaling", "S5 +outlier removal"]
STEP_LABEL = {"imputation": "S1 domain imputation", "ordinal": "S2 ordinal coding", "creation": "S3 feature creation",
              "logscale": "S4 log and scaling", "rule": "S5 outlier rule"}
LEARNER = {"ridge": "ridge regression", "hgb": "gradient boosting"}


def compute():
    with threadpool_limits(limits=1):                                 # all linear algebra on one thread (see README)
        c = pipeline.load_context()
        log(f"development set: {len(c.X_dev)} houses, {len(c.folds)} folds")
        rows, res, cmp = modeling.ladder(c.X_dev, c.y_dev, c.folds)
        out = {"ladder": rows, "ladder_learners": cmp, "ladder_steps": modeling.ladder_steps(res)}
        log("RQ1 ladder (6 rungs, 2 learners) done")
        out["attribution"] = modeling.attribution(c.X_dev, c.y_dev, c.folds, res)
        log("RQ1 credit of each step in every order (32 combinations of the five steps, both learners) done")
        out["boosting_settings"] = modeling.boosting_settings(c.X_dev, c.y_dev, c.folds, res)
        log("RQ1 sensitivity of boosting to its settings (12 settings) done")
        rfe_summary, rfe_rec = modeling.rfe_cv(c.X_dev, c.y_dev, c.folds)
        coef_folds = {k: [r["coef"][k] for r in rfe_rec] for k in rfe_rec[0]["coef"]}
        rfe_summary["coef_folds"] = {k: {"min": float(min(v)), "max": float(max(v)), "mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)),
                                         "n_negative": int(sum(x < 0 for x in v)), "values": v} for k, v in coef_folds.items()}
        out["rfe_cv"] = rfe_summary
        out["rfe_cv_folds"] = [{k: r[k] for k in ("fold", "p_cols", "k_1se", "k_best", "alpha_full", "alpha_sub", "rmsle_full", "rmsle_sub", "mae_full", "mae_sub", "selected")} for r in rfe_rec]
        log("RQ2 selection nested in the folds done")
    pipeline.save_state(NAME, {"res": res, "rfe_rec": rfe_rec})
    log("wrote " + os.path.relpath(pipeline.write_metrics(NAME, out)))


def tables():
    """The tables of the phase as CSV files, built from the metrics file."""
    M = pipeline.read_metrics(NAME)
    at = M["attribution"]; steps = at["steps"]
    def mean_of(model, on, metric):
        key = "+".join(s for s in steps if s in on) or "none"
        return float(np.mean(at[model]["subsets"][key][metric]))
    by = {(r["model"], r["stage"]): r for r in M["ladder"]}
    rows = []
    for i, stage in enumerate(RUNGS):
        on = set(steps[:i])
        row = {"rung": stage, "columns_after_encoding": by[("ridge", stage)]["n_feat"]}
        for m in ("ridge", "hgb"):
            r = by[(m, stage)]
            row.update({f"{m}_rmsle": r["rmsle_mean"], f"{m}_rmsle_le4000": mean_of(m, on, "rmsle_regular"), f"{m}_mae_usd_le4000": mean_of(m, on, "mae_regular"),
                        f"{m}_change_vs_S0": r["diff_vs_S0"], f"{m}_ci_lo": r["ci_lo"], f"{m}_ci_hi": r["ci_hi"]})
        rows.append(row)
    pipeline.table("04_ladder_cv", rows)
    rows = []
    for m in ("ridge", "hgb"):
        for scope, metric in (("all test houses", "rmsle"), ("test houses at or below 4,000 sq ft", "rmsle_regular")):
            A = at[m][metric]
            for s in steps:
                for how in ("first", "shapley", "last"):
                    d = A["steps"][s][how]
                    rows.append({"learner": LEARNER[m], "scope": scope, "step": STEP_LABEL[s], "credit": {"first": "added first", "shapley": "average over all 120 orders", "last": "added last"}[how],
                                 "change_in_rmsle": d["diff"], "ci_lo": d["lo"], "ci_hi": d["hi"],
                                 "share_of_total_change": A["steps"][s].get("share_of_total") if how == "shapley" else None})
    pipeline.table("04_credit_by_order", rows)
    B = M["boosting_settings"]
    pipeline.table("04_boosting_settings", [{"max_leaf_nodes": g["max_leaf_nodes"], "min_samples_leaf": g["min_samples_leaf"], "rmsle": g["rmsle"], "rmsle_le4000": g["rmsle_regular"],
                                            "mae_usd_le4000": g["mae_regular"], "minus_ridge_le4000": g["minus_ridge_regular"]["diff"], "ci_lo": g["minus_ridge_regular"]["lo"],
                                            "ci_hi": g["minus_ridge_regular"]["hi"], "fixed_setting_of_the_study": i == B["paper_index"], "lowest_error": i == B["best_index"]}
                                           for i, g in enumerate(B["grid"])])
    pipeline.table("04_rfe_folds", [{"fold": r["fold"], "columns": r["p_cols"], "columns_kept": r["k_1se"], "columns_at_lowest_error": r["k_best"], "rmsle_all_columns": r["rmsle_full"],
                                    "rmsle_subset": r["rmsle_sub"], "difference": r["rmsle_sub"] - r["rmsle_full"]} for r in M["rfe_cv_folds"]])
    log("wrote outputs/tables/04_ladder_cv, 04_credit_by_order, 04_boosting_settings, 04_rfe_folds")


if __name__ == "__main__":
    if "--reuse" not in sys.argv:
        compute()
    tables()
