#!/usr/bin/env python3
"""CRISP-DM phase 3: Data Preparation.

Fixes the development and hold-out sets and the folds, defines the feature ladder S0 to S5, and writes the processed
data that the final model sees.

Preparation is not a one-off cleaning step in this project. Every rung is a transformer inside one scikit-learn
pipeline, so its medians, category lists, skewness tests, and scaling constants are learned again from the training
rows of every split in phases 4 and 5; fitting them once on all rows would leak information from the test rows. The
files in data/processed/ are therefore a record, not an input: no script reads them back.

    python scripts/03_data_preparation.py        a few seconds

Writes outputs/metrics/03_data_preparation.json, outputs/tables/03_*.csv, Figure 2 (outputs/figures/fig2_flow), and
    data/processed/split_assignments.csv     every house: development or hold-out, and its test fold in each repetition
    data/processed/features_engineered.csv   all houses after cleaning, ordinal coding, and feature creation (99 columns)
    data/processed/model_matrix.csv          the numeric matrix of the final model (after log, scaling, one-hot encoding)
"""
import hashlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np                                                    # noqa: E402
import pandas as pd                                                   # noqa: E402
from threadpoolctl import threadpool_limits                           # noqa: E402

from ames import pipeline                                             # noqa: E402
from ames.config import N_REPEATS, N_SPLITS, OUTLIER_SQFT, PROCESSED, SUFFIX   # noqa: E402
from ames.data import regular_rows                                    # noqa: E402
from ames.pipeline import log                                         # noqa: E402
from ames.preparation import (CREATED_DEFINITIONS, DROP, ENGINEERED, ORDINAL_MAPS, STAGE_ADDS, STAGES, FeatureCreator, make_prep)   # noqa: E402

NAME = "03_data_preparation"


def main():
    with threadpool_limits(limits=1):
        c = pipeline.load_context()
        pipeline.ensure_dirs()
        n_dev = len(c.X_dev)
        split = {"n": len(c.X), "n_dev": len(c.idx_dev), "n_hold": len(c.idx_hold), "n_folds": len(c.folds),
                 "giant_in_dev": int((c.X_dev["GrLivArea"] > OUTLIER_SQFT).sum()), "giant_in_hold": int((c.X_hold["GrLivArea"] > OUTLIER_SQFT).sum()),
                 "hold_ids_sha256": hashlib.sha256(",".join(map(str, sorted(c.raw.iloc[c.idx_hold]["Id"]))).encode()).hexdigest()}
        log(f"split: development {split['n_dev']}, hold-out {split['n_hold']}; {split['n_folds']} folds; houses above 4,000 sq ft: "
            f"{split['giant_in_dev']} in development, {split['giant_in_hold']} in hold-out")

        # 1. Who is where: the split and the test fold of every development house in each repetition
        ids = c.raw["Id"].to_numpy()
        assign = pd.DataFrame({"Id": ids, "set": "development"}); assign.loc[c.idx_hold, "set"] = "hold-out"
        for r in range(N_REPEATS):
            fold = np.zeros(n_dev, dtype=int)
            for k, (_, te) in enumerate(c.folds[r * N_SPLITS:(r + 1) * N_SPLITS]):
                fold[te] = k + 1
            col = pd.Series(pd.NA, index=assign.index, dtype="Int64"); col.iloc[c.idx_dev] = fold
            assign[f"test_fold_repetition_{r + 1}"] = col
        assign["above_4000_sqft"] = (c.X["GrLivArea"] > OUTLIER_SQFT).to_numpy().astype(int)
        f_assign = os.path.join(PROCESSED, f"split_assignments{SUFFIX}.csv"); assign.to_csv(f_assign, index=False, lineterminator="\n")

        # 2. The ladder: what each rung adds and how many model columns it produces on the development set
        rows = []
        for stage, kw in STAGES.items():
            keep = regular_rows(c.X_dev, np.arange(n_dev)) if DROP[stage] else np.arange(n_dev)
            p = make_prep(**kw); M = p.fit_transform(c.X_dev.iloc[keep], c.y_dev[keep])
            n_num = len(p.named_steps["encode"].named_transformers_["num"].feature_names_in_)
            rows.append({"rung": stage, "adds": STAGE_ADDS[stage], "training_rows": int(len(keep)), "model_columns": int(M.shape[1]),
                         "numeric_columns": int(n_num), "one_hot_columns": int(M.shape[1] - n_num), **{k: str(v) for k, v in kw.items()}})
        pipeline.table("03_feature_ladder", rows)
        pipeline.table("03_created_features", [{"feature": f, "family": next(g for g, v in FeatureCreator.GROUPS.items() if f in v), "definition": CREATED_DEFINITIONS[f]}
                                               for f in FeatureCreator.CREATED])
        pipeline.table("03_ordinal_codings", [{"column": col, "coding": ", ".join(f"{k} = {v}" for k, v in m.items())} for col, m in ORDINAL_MAPS.items()])

        # 3. The processed data of the final model: preparation fitted on the development houses at or below 4,000 sq ft
        keep = regular_rows(c.X_dev, np.arange(n_dev))
        prep = make_prep(**ENGINEERED).fit(c.X_dev.iloc[keep], c.y_dev[keep])
        used = np.zeros(len(c.X), dtype=int); used[c.idx_dev[keep]] = 1
        head = pd.DataFrame({"Id": ids, "set": assign["set"], "used_to_fit_preparation": used, "SalePrice": c.y_price.to_numpy(), "log1p_SalePrice": c.y})
        readable = c.X
        for _, step in prep.steps[:-1]:                               # after cleaning, ordinal coding, and feature creation
            readable = step.transform(readable)
        matrix = prep.transform(c.X)                                  # after log, scaling, and one-hot encoding
        f_feat = os.path.join(PROCESSED, f"features_engineered{SUFFIX}.csv"); f_mat = os.path.join(PROCESSED, f"model_matrix{SUFFIX}.csv")
        pd.concat([head, readable.reset_index(drop=True)], axis=1).to_csv(f_feat, index=False, float_format="%.10g", lineterminator="\n")
        pd.concat([head, matrix.reset_index(drop=True)], axis=1).to_csv(f_mat, index=False, float_format="%.6g", lineterminator="\n")
        clean, skew, scale = prep.named_steps["clean"], prep.named_steps["encode"].named_transformers_["num"].named_steps["skew"], prep.named_steps["encode"].named_transformers_["num"].named_steps["scale"]
        num_cols = list(skew.feature_names_in_)
        pipeline.table("03_fitted_preparation", [{"column": col, "log_transformed": col in skew.cols_, "mean_after_log": float(m), "sd_after_log": float(s)}
                                                 for col, m, s in zip(num_cols, scale.mean_, scale.scale_)])
        prepared = {"n_training_rows": int(len(keep)), "n_columns_readable": int(readable.shape[1]), "n_created": len(FeatureCreator.CREATED),
                    "n_ordinal_columns": len(ORDINAL_MAPS), "n_model_columns": int(matrix.shape[1]), "n_numeric_columns": len(num_cols),
                    "n_one_hot_columns": int(matrix.shape[1] - len(num_cols)), "n_log_transformed": len(skew.cols_), "log_transformed": list(skew.cols_),
                    "lot_frontage_median": float(clean.medians_["LotFrontage"]), "electrical_mode": str(clean.elec_mode_),
                    "model_columns_by_rung": {r["rung"]: r["model_columns"] for r in rows},
                    "files_sha256": {os.path.basename(f): pipeline.sha256_file(f) for f in (f_assign, f_feat, f_mat)}}
        log("wrote " + os.path.relpath(pipeline.write_metrics(NAME, {"split": split, "prepared": prepared})))
        log(f"final model: {prepared['n_training_rows']} training rows, {prepared['n_model_columns']} columns "
            f"({prepared['n_numeric_columns']} numeric, of which {prepared['n_log_transformed']} log-transformed; {prepared['n_one_hot_columns']} one-hot)")

        import matplotlib
        matplotlib.use("Agg")
        from ames import figures
        figures.fig_flow({"split": split})
        log("wrote data/processed/*.csv, outputs/tables/03_*.csv, and outputs/figures/fig2_flow")


if __name__ == "__main__":
    main()
