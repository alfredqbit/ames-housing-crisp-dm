"""Recursive feature elimination (Guyon et al., 2002) with a ridge learner, as benchmarked in Assignment 5.

The subset size is chosen by an inner cross-validation on the training rows with the one-standard-error rule: the
smallest subset whose mean inner score is within one standard error of the best. Selection sees training rows only."""
import itertools
import numpy as np
from sklearn.feature_selection import RFE, RFECV
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import KFold

RFE_STEP = 5            # columns removed per elimination round
INNER_FOLDS = 5
ALPHAS = np.logspace(-2, 3, 30)     # the ridge penalty grid of the Assignment 3 pipeline


def one_se_size(cv_results, n_inner=INNER_FOLDS):
    ks = np.asarray(cv_results["n_features"]); mean = np.asarray(cv_results["mean_test_score"])
    std = np.asarray(cv_results["std_test_score"])
    best = int(np.argmax(mean)); se_best = std[best] / np.sqrt(n_inner)
    return int(ks[mean >= mean[best] - se_best].min()), int(ks[best])


def rfe_select(M, y, seed):
    """M: engineered training matrix (numpy), y: log price. Returns the support of the 1-SE subset, its size, the
    size with the best inner score, and the penalty of the full model (the RFE ranking uses the same penalty)."""
    full = RidgeCV(alphas=ALPHAS).fit(M, y)
    est = Ridge(alpha=float(full.alpha_))
    inner = KFold(INNER_FOLDS, shuffle=True, random_state=seed)
    rfecv = RFECV(est, step=RFE_STEP, cv=inner, scoring="neg_root_mean_squared_error", min_features_to_select=5).fit(M, y)
    k_1se, k_best = one_se_size(rfecv.cv_results_)
    support = RFE(est, n_features_to_select=k_1se, step=RFE_STEP).fit(M, y).support_
    cvr = rfecv.cv_results_
    path = {"n_features": [int(v) for v in cvr["n_features"]], "rmse_mean": [float(-v) for v in cvr["mean_test_score"]],
            "rmse_se": [float(v / np.sqrt(INNER_FOLDS)) for v in cvr["std_test_score"]]}
    return {"support": support, "k_1se": k_1se, "k_best": k_best, "alpha_full": float(full.alpha_), "full_model": full, "path": path}


def fit_subset(M, y, support):
    return RidgeCV(alphas=ALPHAS).fit(M[:, support], y)


def jaccard(a, b):
    return len(a & b) / len(a | b) if (a | b) else 1.0


def stability(sets, universe):
    """Mean pairwise Jaccard similarity and the stability statistic of Nogueira et al. (2018) for selected sets."""
    names = sorted(universe)
    Z = np.array([[1.0 if n in s else 0.0 for n in names] for s in sets])
    kbar = Z.sum(axis=1).mean(); d = len(names)
    phi = 1 - Z.var(axis=0, ddof=1).mean() / ((kbar / d) * (1 - kbar / d))
    pj = [jaccard(a, b) for a, b in itertools.combinations(sets, 2)]
    freq = Z.mean(axis=0)
    return {"phi": float(phi), "jaccard_mean": float(np.mean(pj)), "jaccard_min": float(np.min(pj)), "jaccard_max": float(np.max(pj)),
            "n_always": int((freq == 1).sum()), "n_never": int((freq == 0).sum()), "d_union": d,
            "freq": {n: float(f) for n, f in zip(names, freq)}}
