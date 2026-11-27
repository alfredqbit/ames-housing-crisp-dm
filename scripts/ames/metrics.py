"""Evaluation: metrics on the log and dollar scales, repeated cross-validation with paired folds, the corrected
resampled t interval of Nadeau and Bengio (2003), and a paired bootstrap for a hold-out set."""
import numpy as np
from scipy import stats
from sklearn.base import clone
from sklearn.model_selection import RepeatedKFold

from .config import SEED, N_SPLITS, N_REPEATS, OUTLIER_SQFT, N_BOOT
from .data import regular_rows


def rmsle(y_log, p_log):
    """Root mean squared error of log(1 + price): the modeling scale and the Kaggle competition metric."""
    return float(np.sqrt(np.mean((np.asarray(y_log) - np.asarray(p_log)) ** 2)))


def dollar_metrics(y_log, p_log):
    y, p = np.expm1(np.asarray(y_log)), np.expm1(np.asarray(p_log))
    return {"rmsle": rmsle(y_log, p_log), "mae_usd": float(np.mean(np.abs(y - p))),
            "mape": float(np.mean(np.abs(p - y) / y)), "within_10pct": float(np.mean(np.abs(p / y - 1) < 0.10)),
            "r2_log": float(1 - np.sum((y_log - p_log) ** 2) / np.sum((y_log - np.mean(y_log)) ** 2)),
            "bias_log": float(np.mean(np.asarray(p_log) - np.asarray(y_log)))}


def cv_folds(n, seed=SEED):
    """The folds of the repeated 5-fold cross-validation; the same folds serve every configuration (paired design)."""
    return list(RepeatedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=seed).split(np.arange(n)))


def cross_validate(pipe, X, y_log, folds, drop=False):
    """Fit a clone of pipe on each training part and score the test part. drop=True removes the houses above
    4,000 sq ft from the TRAINING rows only; test rows are never removed. Returns per-fold results and predictions.
    Every error is recorded twice: on all test houses, and ("regular") on the test houses at or below 4,000 sq ft."""
    out = {"rmsle": [], "rmsle_regular": [], "mae_usd": [], "mae_regular": [], "r2": [], "n_feat": [], "pred": [], "te": []}
    for tr, te in folds:
        tr = regular_rows(X, tr) if drop else tr
        m = clone(pipe).fit(X.iloc[tr], y_log[tr])
        p = m.predict(X.iloc[te])
        reg = X.iloc[te]["GrLivArea"].to_numpy() <= OUTLIER_SQFT
        d = dollar_metrics(y_log[te], p)
        out["rmsle"].append(d["rmsle"]); out["rmsle_regular"].append(rmsle(y_log[te][reg], p[reg]))
        out["mae_usd"].append(d["mae_usd"]); out["r2"].append(d["r2_log"])
        out["mae_regular"].append(float(np.mean(np.abs(np.expm1(y_log[te][reg]) - np.expm1(p[reg])))))
        out["n_feat"].append(int(m.steps[-1][1].n_features_in_)); out["pred"].append(p); out["te"].append(te)
    return out


def corrected_interval(d, n_splits=N_SPLITS, conf=0.95):
    """Mean of J paired fold differences with the corrected resampled t interval. The variance of the mean is
    (1/J + n_test/n_train) s^2, where n_test/n_train = 1/(k - 1) for k-fold cross-validation; the plain 1/J
    understates it because training sets overlap (Nadeau & Bengio, 2003; Bouckaert & Frank, 2004)."""
    d = np.asarray(d, float); J = len(d)
    se = float(np.sqrt((1.0 / J + 1.0 / (n_splits - 1)) * d.var(ddof=1)))
    half = float(stats.t.ppf(0.5 + conf / 2, J - 1) * se)
    m = float(d.mean())
    return {"diff": m, "se": se, "lo": m - half, "hi": m + half, "t": m / se if se > 0 else float("nan"),
            "p": float(2 * stats.t.sf(abs(m / se), J - 1)) if se > 0 else float("nan"), "J": J}


def bootstrap_diff(y_log, p_a, p_b, n_boot=N_BOOT, seed=SEED):
    """Paired bootstrap over houses for RMSLE(a) - RMSLE(b) on one hold-out set (percentile interval)."""
    y_log, p_a, p_b = map(np.asarray, (y_log, p_a, p_b)); n = len(y_log)
    rng = np.random.default_rng(seed); out = np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, n, n)
        out[b] = rmsle(y_log[i], p_a[i]) - rmsle(y_log[i], p_b[i])
    return {"diff": rmsle(y_log, p_a) - rmsle(y_log, p_b), "lo": float(np.quantile(out, 0.025)), "hi": float(np.quantile(out, 0.975)),
            "share_below_zero": float(np.mean(out < 0))}
