#!/usr/bin/env python3
"""CRISP-DM phase 6: Deployment.

Turns the evaluated model into something another person can use and audit:

    outputs/models/ames_ridge_engineered.joblib   the fitted pipeline (preparation and ridge regression in one object)
    outputs/models/model_metadata.json            what it was fitted on, with which software, its error bands, and
                                                  the ranges and categories it saw in training
    outputs/models/MODEL_CARD.md                  intended use, evaluation, limits, and a plan for monitoring
    outputs/tables/06_holdout_predictions.csv     its predictions for the 292 hold-out houses, with bands and flags
    outputs/tables/06_band_coverage.csv           how often the bands contained the actual price on the hold-out set
    data/processed/example_new_houses.csv         five hold-out houses without their prices, as input for predict.py

    python scripts/06_deployment.py        a few seconds
    python scripts/predict.py data/processed/example_new_houses.csv

The script tests itself: the saved file, loaded again, must reproduce the hold-out error that phase 5 reported.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np                                                    # noqa: E402
import pandas as pd                                                   # noqa: E402
import sklearn                                                        # noqa: E402
from threadpoolctl import threadpool_limits                           # noqa: E402

from ames import __version__, deployment, metrics, pipeline          # noqa: E402
from ames.config import DATA_SHA256, METRICS, N_SPLITS, OUTLIER_SQFT, PROCESSED, SEED, SUFFIX   # noqa: E402
from ames.pipeline import log                                         # noqa: E402
from ames.preparation import ENGINEERED, pipeline_for, ridge_model    # noqa: E402

NAME = "06_deployment"


def main():
    with threadpool_limits(limits=1):
        c = pipeline.load_context()
        E = pipeline.read_metrics("05_evaluation")                     # the evaluation that this model has to match
        model, keep = deployment.fit_final(c.X_dev, c.y_dev)
        X_train = c.X_dev.iloc[keep]
        ridge = model.named_steps["model"]
        log(f"fitted ridge regression on {len(keep)} houses and {ridge.n_features_in_} columns; penalty alpha = {ridge.alpha_:.4g}")

        # Error bands from the first repetition of the cross-validation: every development house is predicted once,
        # by a model that did not see it. Houses above 4,000 sq ft are outside the scope of the model and of the bands.
        cv = metrics.cross_validate(pipeline_for(ENGINEERED, ridge_model()), c.X_dev, c.y_dev, c.folds[:N_SPLITS], drop=True)
        oof = np.empty(len(c.y_dev))
        for p, te in zip(cv["pred"], cv["te"]):
            oof[te] = p
        scope_dev = (c.X_dev["GrLivArea"] <= OUTLIER_SQFT).to_numpy()
        normal_dev = (c.X_dev["SaleCondition"] == "Normal").to_numpy()
        bands = deployment.error_bands(c.y_dev[scope_dev], oof[scope_dev], normal_dev[scope_dev])
        stored = os.path.join(METRICS, f"predictions{SUFFIX}.npz")
        oof_check = float(np.max(np.abs(np.load(stored)["oof1_ridge_eng"] - oof))) if os.path.exists(stored) else None

        meta = {"name": "ames_ridge_engineered", "package_version": __version__, "seed": SEED, "data_sha256": DATA_SHA256,
                "target": "log(1 + SalePrice)", "learner": "RidgeCV (30 penalties from 0.01 to 1,000, leave-one-out)", "alpha": float(ridge.alpha_),
                "n_training_rows": int(len(keep)), "n_model_columns": int(ridge.n_features_in_), "feature_rung": "S5 +outlier removal",
                "software": {"python": sys.version.split()[0], "scikit_learn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__},
                "error_bands": bands, "error_band_source": f"out-of-fold errors of {int(scope_dev.sum())} development houses at or below 4,000 sq ft (first repetition, {N_SPLITS} folds)",
                "training_scope": deployment.training_scope(X_train)}
        deployment.save(model, meta)
        loaded, meta2 = deployment.load()

        # Self-test 1: the file, loaded again, gives the hold-out error that phase 5 reported
        hold_raw = c.raw.iloc[c.idx_hold].reset_index(drop=True)
        pred, p_log, flags = deployment.predict_frame(loaded, hold_raw.drop(columns=["SalePrice"]), meta2)
        rmsle_file = metrics.rmsle(c.y_hold, p_log); rmsle_phase5 = E["holdout"]["ridge | engineered"]["rmsle"]
        ok = abs(rmsle_file - rmsle_phase5) < 1e-12
        log(f"self-test: hold-out RMSLE of the saved model {rmsle_file:.6f}; phase 5 reported {rmsle_phase5:.6f}: {'identical' if ok else 'DIFFERENT'}")

        # Self-test 2: do the bands, built on the development set, hold on the hold-out set?
        price = np.expm1(c.y_hold); normal_hold = (hold_raw["SaleCondition"] == "Normal").to_numpy()
        coverage = []
        for group, mask in (("normal sales", normal_hold), ("other sales", ~normal_hold), ("all sales", np.ones(len(price), bool))):
            row = {"group": group, "holdout_houses": int(mask.sum())}
            for lv in sorted(k for k in bands["normal"] if k.isdigit()):
                inside = (price >= pred[f"lower_{lv}"].to_numpy()) & (price <= pred[f"upper_{lv}"].to_numpy())
                row[f"nominal_{lv}"] = int(lv) / 100; row[f"covered_{lv}"] = float(inside[mask].mean())
                row[f"median_width_usd_{lv}"] = float(np.median((pred[f"upper_{lv}"] - pred[f"lower_{lv}"]).to_numpy()[mask]))
            coverage.append(row)
        pipeline.table("06_band_coverage", coverage)
        pipeline.table("06_error_bands", [{"group": g, "development_houses": b["n"], "median_error_log": b["median"],
                                           **{f"{k}_{side}_pct": float(100 * np.expm1(b[k][j])) for k in sorted(k for k in b if k.isdigit()) for j, side in enumerate(("lower", "upper"))}}
                                          for g, b in bands.items()])

        out = pred.copy()
        out.insert(1, "SaleCondition", hold_raw["SaleCondition"]); out.insert(2, "actual_price", price)
        out.insert(4, "error_pct", 100 * (out["predicted_price"] / out["actual_price"] - 1))
        pipeline.ensure_dirs()
        out.to_csv(os.path.join(pipeline.TABLES, f"06_holdout_predictions{SUFFIX}.csv"), index=False, float_format="%.2f", lineterminator="\n")
        example = hold_raw.sort_values("Id").head(5).drop(columns=["SalePrice"])
        example.to_csv(os.path.join(PROCESSED, f"example_new_houses{SUFFIX}.csv"), index=False, na_rep="NA", lineterminator="\n")

        D = {"model": {k: v for k, v in meta.items() if k != "training_scope"},
             "self_test": {"holdout_rmsle_saved_model": rmsle_file, "holdout_rmsle_phase_5": rmsle_phase5, "identical": bool(ok),
                           "max_abs_diff_out_of_fold_vs_phase_5": oof_check},
             "band_coverage": coverage,
             "holdout_flags": {f: int(flags[f].sum()) for f in flags.columns}, "n_holdout_flagged": int((flags.sum(axis=1) > 0).sum()),
             "holdout": {"n": int(len(price)), "median_abs_error_pct": float(np.median(np.abs(out["error_pct"]))), "mae_usd": float(np.mean(np.abs(out["predicted_price"] - out["actual_price"])))},
             "files_sha256": {"model_metadata": pipeline.sha256_file(deployment.META_FILE)}}
        log("wrote " + os.path.relpath(pipeline.write_metrics(NAME, D)))

        from ames import report
        with open(deployment.CARD_FILE, "w", encoding="utf-8", newline="\n") as f:
            f.write(report.model_card(meta, D))
        a = next(r for r in coverage if r["group"] == "all sales")
        log(f"bands on the hold-out set: the 90% band held {100 * a['covered_90']:.1f}% of the prices, the 80% band {100 * a['covered_80']:.1f}%")
        log(f"hold-out houses with at least one flag: {D['n_holdout_flagged']} of {len(price)} {D['holdout_flags']}")
        log("wrote outputs/models/ (model, metadata, model card), outputs/tables/06_*.csv, and data/processed/example_new_houses.csv")
        if not ok:
            sys.exit("the saved model does not reproduce the hold-out error of phase 5")


if __name__ == "__main__":
    main()
