#!/usr/bin/env python3
"""CRISP-DM phase 2: Data Understanding.

Describes the data file before anything is fitted: size and types, missing values and what a missing code means,
the distribution of price, sales by year, the four houses above 4,000 sq ft, the relationships that shaped the
feature engineering, and checks of the quality of the records.

    python scripts/02_data_understanding.py        a few seconds

Writes outputs/metrics/02_data_understanding.json, outputs/tables/02_*.csv, Figure 1 (outputs/figures/fig1_data), and
data/data_dictionary.csv (one line per column of the file).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np                                                    # noqa: E402
from threadpoolctl import threadpool_limits                           # noqa: E402

from ames import data, pipeline, understanding                        # noqa: E402
from ames.config import ROOT, SUFFIX                                  # noqa: E402
from ames.pipeline import log                                         # noqa: E402

NAME = "02_data_understanding"


def main():
    with threadpool_limits(limits=1):
        raw, X, y_price, y_log = data.load()                           # raises if the file is not the one the study used
        log(f"data file verified (SHA-256): {X.shape[0]} houses, {X.shape[1]} predictors")
        out = {"eda": understanding.eda(raw, X, y_price), "data_facts": understanding.data_facts(X), "quality": understanding.quality(raw, X, y_price)}
        log("wrote " + os.path.relpath(pipeline.write_metrics(NAME, out)))

        E, F, Q = out["eda"], out["data_facts"], out["quality"]
        num = X.select_dtypes(include="number")
        cat = X.drop(columns=num.columns)
        pipeline.table("02_missing_values", [{"column": c, "missing": int(X[c].isna().sum()), "share": float(X[c].isna().mean()),
                                              "meaning": "the house lacks the feature" if c in F["structural_missing"] else "unknown value"}
                                             for c in sorted(F["columns_with_missing"], key=lambda c: -X[c].isna().sum())])
        d = num.describe().T
        pipeline.table("02_numeric_summary", [{"column": c, "mean": float(d.loc[c, "mean"]), "sd": float(d.loc[c, "std"]), "min": float(d.loc[c, "min"]),
                                               "median": float(d.loc[c, "50%"]), "max": float(d.loc[c, "max"]), "skewness": float(num[c].skew()),
                                               "share_zero": float((num[c] == 0).mean()), "r_with_log_price": float(num[c].corr(y_log))}
                                              for c in sorted(num.columns, key=lambda c: -abs(num[c].corr(y_log)))])
        pipeline.table("02_categorical_summary", [{"column": c, "levels": int(cat[c].nunique()), "most_frequent": str(cat[c].value_counts().index[0]),
                                                   "share_most_frequent": float(cat[c].value_counts(normalize=True, dropna=False).iloc[0]),
                                                   "missing": int(cat[c].isna().sum())} for c in cat.columns])
        pipeline.table("02_price_by_year", [{"year_sold": int(k), "sales": E["sales_by_year"][k], "median_price_usd": E["median_price_by_year"][k],
                                             "mean_log_price": E["mean_logprice_by_year"][k]} for k in E["sales_by_year"]])
        pipeline.table("02_houses_above_4000_sqft", E["giant"])
        pipeline.table("02_data_quality", Q["checks"])
        import pandas as pd
        pd.DataFrame(understanding.dictionary(raw)).to_csv(os.path.join(ROOT, "data", f"data_dictionary{SUFFIX}.csv"), index=False, lineterminator="\n")
        C = np.array(E["size_corr"])
        pipeline.table("02_size_correlations", [dict({"measure": n}, **{m: float(C[i, j]) for j, m in enumerate(E["size_corr_names"])}) for i, n in enumerate(E["size_corr_names"])])

        import matplotlib
        matplotlib.use("Agg")
        from ames import figures
        figures.fig_data(out)
        log(f"price: median ${E['price_median']:,.0f}, skewness {E['price_skew']:.2f} (log price {E['logprice_skew']:.2f})")
        log(f"missing: {F['n_columns_with_missing']} columns have NA; in {F['n_structural_missing']} of them NA means that the house lacks the feature")
        log(f"quality: {Q['n_checks']} checks, {Q['n_checks_with_failures']} with rows that fail (see outputs/tables/02_data_quality.csv)")
        log("wrote outputs/tables/02_*.csv, outputs/figures/fig1_data, and data/data_dictionary.csv")


if __name__ == "__main__":
    main()
