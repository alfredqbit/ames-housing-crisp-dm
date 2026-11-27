"""CRISP-DM phase 6, Deployment: the fitted model as a file, and the checks that run before it scores a house.

fit_final()      the engineered ridge pipeline (rung S5) fitted on the development set
error_bands()    an empirical band for one prediction, from the cross-validated errors of the development houses
training_scope() the ranges and categories that the model saw in training
validate()       input checks: columns, types, and one flag for every way a house falls outside what was evaluated
predict_frame()  predictions in dollars with the band and the flags
read_houses()    read a CSV of houses the way the study read its data file

The model is the one that phase 5 evaluated: it is fitted on the development set only, so the hold-out results
describe this very object. A model refitted on all 1,460 houses would have no untouched test.
"""
import json
import os

import joblib
import numpy as np
import pandas as pd

from .config import MODELS, OUTLIER_SQFT, SUFFIX
from .data import regular_rows
from .preparation import ENGINEERED, pipeline_for, ridge_model

MODEL_FILE = os.path.join(MODELS, f"ames_ridge_engineered{SUFFIX}.joblib")
META_FILE = os.path.join(MODELS, f"model_metadata{SUFFIX}.json")
CARD_FILE = os.path.join(MODELS, f"MODEL_CARD{SUFFIX}.md")
BAND_LEVELS = (0.80, 0.90)
SALE_YEARS = (2006, 2010)

FLAGS = {
    "above_4000_sqft": "living area above 4,000 sq ft: no such house was used to fit the model",
    "sale_not_normal": "sale condition is not Normal: the evaluation found clearly larger errors on such sales",
    "outside_2006_2010": "year of sale outside 2006 to 2010: the model does not adjust prices for time",
    "unseen_category": "a category that the model never saw in training (it is encoded as all zeros)",
    "outside_training_range": "a numeric value outside the range seen in training",
    "unexpected_missing": "a missing value in a column that had none in training",
}


def fit_final(X_dev, y_dev):
    """The engineered ridge pipeline fitted on the development houses at or below 4,000 sq ft (the S5 rule)."""
    keep = regular_rows(X_dev, np.arange(len(X_dev)))
    return pipeline_for(ENGINEERED, ridge_model()).fit(X_dev.iloc[keep], y_dev[keep]), keep


def error_bands(y_log, p_log, normal, levels=BAND_LEVELS):
    """Percentiles of the cross-validated error log(1 + price) - log(1 + prediction), by kind of sale.

    y_log, p_log: prices and out-of-fold predictions of houses that the predicting model did not see.
    normal: True where the sale condition is Normal. The band of a new house is its prediction shifted by the
    percentiles of its group; it is an empirical band and assumes that new houses resemble the development houses."""
    res = np.asarray(y_log) - np.asarray(p_log); normal = np.asarray(normal, bool)
    out = {}
    for name, mask in (("normal", normal), ("other", ~normal)):
        r = res[mask]
        out[name] = {"n": int(mask.sum()), "median": float(np.median(r)),
                     **{f"{int(round(100 * lv))}": [float(np.quantile(r, (1 - lv) / 2)), float(np.quantile(r, 1 - (1 - lv) / 2))] for lv in levels}}
    return out


def training_scope(X_train):
    """Ranges of the numeric columns and levels of the categorical columns in the training rows."""
    num = [c for c in X_train.select_dtypes(include="number").columns if c != "MSSubClass"]     # building class is a code, not a quantity
    cat = [c for c in X_train.columns if c not in num]
    return {"columns": list(X_train.columns), "numeric": {c: [float(X_train[c].min()), float(X_train[c].max())] for c in num},
            "categorical": {c: sorted(str(v) for v in X_train[c].dropna().unique()) for c in cat},
            "columns_with_missing": sorted(c for c in X_train.columns if X_train[c].isna().any())}


def read_houses(path):
    """Read houses the way the study read its data: only "NA" and the empty string are missing values."""
    return pd.read_csv(path, keep_default_na=False, na_values=["NA", ""])


def validate(df, scope):
    """Check a table of houses against what the model saw. Returns (X, flags, notes).

    X: the predictor columns in training order. flags: one boolean column per entry of FLAGS. notes: for every row,
    the columns behind its flags. Raises ValueError when a column is missing or a numeric column is not numeric."""
    missing = [c for c in scope["columns"] if c not in df.columns]
    if missing:
        raise ValueError(f"{len(missing)} required column(s) missing: {', '.join(missing[:10])}{' ...' if len(missing) > 10 else ''}")
    X = df[scope["columns"]].copy()
    bad = [c for c in scope["numeric"] if not pd.api.types.is_numeric_dtype(X[c])]
    if bad:
        raise ValueError(f"column(s) that must be numeric are not: {', '.join(bad[:10])}")
    flags = pd.DataFrame(False, index=X.index, columns=list(FLAGS))
    notes = [[] for _ in range(len(X))]

    def mark(flag, mask, col=None):
        mask = np.asarray(mask, bool); flags[flag] |= mask
        if col is not None:
            for i in np.flatnonzero(mask):
                notes[i].append(col)

    mark("above_4000_sqft", X["GrLivArea"] > OUTLIER_SQFT)
    mark("sale_not_normal", X["SaleCondition"] != "Normal")
    mark("outside_2006_2010", ~X["YrSold"].between(*SALE_YEARS))
    for c, levels in scope["categorical"].items():
        v = X[c]; seen = v.astype("string").isin(levels) if c != "MSSubClass" else v.astype("Int64").astype("string").isin(levels)
        mark("unseen_category", v.notna() & ~seen, c)
    for c, (lo, hi) in scope["numeric"].items():
        if c == "GrLivArea":                                           # reported by its own flag
            continue
        mark("outside_training_range", (X[c] < lo) | (X[c] > hi), c)
    for c in scope["columns"]:
        if c not in scope["columns_with_missing"]:
            mark("unexpected_missing", X[c].isna(), c)
    return X, flags, ["; ".join(n) for n in notes]


def predict_frame(model, df, meta):
    """Predicted prices with the empirical band of each house's kind of sale, and the flags of validate()."""
    X, flags, notes = validate(df, meta["training_scope"])
    p_log = model.predict(X)
    normal = (X["SaleCondition"] == "Normal").to_numpy()
    out = pd.DataFrame(index=df.index)
    if "Id" in df.columns:
        out["Id"] = df["Id"]
    out["predicted_price"] = np.expm1(p_log)
    for lv in sorted(k for k in meta["error_bands"]["normal"] if k.isdigit()):
        lo = np.where(normal, meta["error_bands"]["normal"][lv][0], meta["error_bands"]["other"][lv][0])
        hi = np.where(normal, meta["error_bands"]["normal"][lv][1], meta["error_bands"]["other"][lv][1])
        out[f"lower_{lv}"] = np.expm1(p_log + lo); out[f"upper_{lv}"] = np.expm1(p_log + hi)
    out["n_flags"] = flags.sum(axis=1).to_numpy()
    out["flags"] = ["; ".join(f for f in FLAGS if flags.at[i, f]) for i in flags.index]
    out["flagged_columns"] = notes
    return out, p_log, flags


def save(model, meta):
    os.makedirs(MODELS, exist_ok=True)
    joblib.dump(model, MODEL_FILE, compress=3)
    with open(META_FILE, "w", encoding="utf-8", newline="\n") as f:
        json.dump(meta, f, indent=1, sort_keys=True)


def load(model_file=MODEL_FILE, meta_file=META_FILE):
    """Load the model and its metadata. A joblib file runs code when it is loaded: load only a file you built
    yourself (python scripts/06_deployment.py rebuilds this one in seconds) or one whose source you trust."""
    for path in (model_file, meta_file):
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} is missing: run python scripts/06_deployment.py first")
    with open(meta_file, encoding="utf-8") as f:
        meta = json.load(f)
    return joblib.load(model_file), meta
