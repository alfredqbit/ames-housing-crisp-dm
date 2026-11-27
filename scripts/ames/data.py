"""Loading the Kaggle Ames training file, checking that it is the file the study used, and splitting it.

In comments, "Assignment 3" is the original study of these data and "Assignment 5" a later rebuild of it from its
written report (see scripts/legacy/)."""
import hashlib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import DATA, DATA_SHA256, SEED, HOLDOUT_SHARE, OUTLIER_SQFT


def load(path=DATA, check_hash=True):
    """Return (raw, X, y_price, y_log). Only "NA" and the empty string are read as missing: pandas would otherwise
    read the legitimate level "None" of MasVnrType as a missing value (an Assignment 3 finding)."""
    if check_hash:
        sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
        if sha != DATA_SHA256:
            raise ValueError(f"train.csv is not the file this study used (SHA-256 {sha})")
    raw = pd.read_csv(path, keep_default_na=False, na_values=["NA", ""])
    X = raw.drop(columns=["Id"]).copy()
    y_price = X.pop("SalePrice")
    return raw, X, y_price, np.log1p(y_price)


def stratified_split(y_price, seed=SEED, test_size=HOLDOUT_SHARE):
    """Development and hold-out row positions; the split is stratified by price decile (the Assignment 3 procedure)."""
    decile = pd.qcut(y_price, 10, labels=False)
    idx_dev, idx_hold = train_test_split(np.arange(len(y_price)), test_size=test_size, random_state=seed, stratify=decile)
    return idx_dev, idx_hold


def permutation_split(n, seed=SEED, n_hold=292):
    """The split that Assignment 5 used when it rebuilt the Assignment 3 study from its written description."""
    perm = np.random.default_rng(seed).permutation(n)
    return np.sort(perm[n_hold:]), np.sort(perm[:n_hold])


def regular_rows(X, idx):
    """Row positions in idx without the houses above 4,000 sq ft (applied to training rows only)."""
    idx = np.asarray(idx)
    return idx[X.iloc[idx]["GrLivArea"].to_numpy() <= OUTLIER_SQFT]
