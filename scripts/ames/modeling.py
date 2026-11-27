"""CRISP-DM phase 4, Modeling: everything that is estimated by cross-validation on the development set.

ladder(), ladder_steps()   the feature-engineering ladder S0 to S5 for ridge regression and gradient boosting (RQ1)
attribution(), shapley()   the credit of each step in every order: all 32 combinations of the five steps (RQ1)
boosting_settings()        how far the boosting results depend on its fixed settings (sensitivity)
rfe_cv()                   recursive feature elimination nested inside every evaluation fold (RQ2)

Scopes. Four houses above 4,000 sq ft carry about a third of the squared log error, so every analysis records its
errors twice: on all test houses, and ("regular") on the test houses at or below 4,000 sq ft.
"""
import itertools
import math

import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from threadpoolctl import threadpool_limits

from .config import SEED, N_SPLITS, OUTLIER_SQFT, N_JOBS
from .data import regular_rows
from .metrics import rmsle, dollar_metrics, cross_validate, corrected_interval
from .preparation import STAGES, DROP, ENGINEERED, ORIGINAL, make_prep, pipeline_for, ridge_model, hgb_model
from .selection import rfe_select, fit_subset, stability, ALPHAS


LEARNERS = {"ridge": ridge_model, "hgb": hgb_model}


SIZE_GROUP = ["GrLivArea", "1stFlrSF", "2ndFlrSF", "TotalBsmtSF", "TotalSF", "QualxSF", "GrLivArea_sq"]


def _ladder_config(model, stage, X_dev, y_dev, folds):
    with threadpool_limits(limits=1):
        return cross_validate(pipeline_for(STAGES[stage], LEARNERS[model]()), X_dev, y_dev, folds, drop=DROP[stage])


def ladder(X_dev, y_dev, folds, n_jobs=N_JOBS):
    """Cumulative stages S0 to S5 for both learners on the same folds. Returns the table rows and the raw fold results."""
    keys = [(model, stage) for model in LEARNERS for stage in STAGES]
    out = Parallel(n_jobs=n_jobs)(delayed(_ladder_config)(m, s, X_dev, y_dev, folds) for m, s in keys)
    res = dict(zip(keys, out))
    rows = []
    for model in LEARNERS:
        base = res[(model, "S0 original")]; prev = None
        for stage in STAGES:
            r = res[(model, stage)]
            d0 = corrected_interval(np.array(r["rmsle"]) - np.array(base["rmsle"]))
            d0r = corrected_interval(np.array(r["rmsle_regular"]) - np.array(base["rmsle_regular"])) if stage != "S0 original" else None
            row = {"model": model, "stage": stage, "rmsle_mean": float(np.mean(r["rmsle"])), "rmsle_sd": float(np.std(r["rmsle"], ddof=1)),
                   "rmsle_regular": float(np.mean(r["rmsle_regular"])), "mae_usd": float(np.mean(r["mae_usd"])), "r2_mean": float(np.mean(r["r2"])),
                   "n_feat": int(np.median(r["n_feat"])), "diff_vs_S0": d0["diff"] if stage != "S0 original" else 0.0,
                   "ci_lo": d0["lo"] if stage != "S0 original" else 0.0, "ci_hi": d0["hi"] if stage != "S0 original" else 0.0,
                   "p": d0["p"] if stage != "S0 original" else None,
                   "reg_diff_vs_S0": d0r["diff"] if d0r else 0.0, "reg_ci_lo": d0r["lo"] if d0r else 0.0, "reg_ci_hi": d0r["hi"] if d0r else 0.0,
                   "rmsle_folds": [float(v) for v in r["rmsle"]]}
            if prev is not None:
                d1 = corrected_interval(np.array(r["rmsle"]) - np.array(prev["rmsle"]))
                row.update({"diff_vs_prev": d1["diff"], "prev_ci_lo": d1["lo"], "prev_ci_hi": d1["hi"], "prev_p": d1["p"]})
            rows.append(row); prev = r
    # the two learners against each other on the same folds, at the first and last rung
    cmp = {}
    for stage in ("S0 original", "S5 +outlier removal"):
        cmp[stage[:2]] = corrected_interval(np.array(res[("hgb", stage)]["rmsle"]) - np.array(res[("ridge", stage)]["rmsle"]))
        cmp[stage[:2] + "_regular"] = corrected_interval(np.array(res[("hgb", stage)]["rmsle_regular"]) - np.array(res[("ridge", stage)]["rmsle_regular"]))
    return rows, res, cmp


METRICS = ("rmsle", "rmsle_regular", "mae_usd", "mae_regular")


def ladder_steps(res):
    """Each rung against the rung before it and against S0, with corrected intervals, for the errors on all test houses
    and on the test houses at or below 4,000 sq ft (RMSLE and mean absolute error in dollars)."""
    rows = []
    for model in LEARNERS:
        names = list(STAGES); base = res[(model, names[0])]
        for prev, stage in zip(names[:-1], names[1:]):
            row = {"model": model, "stage": stage}
            for metric in METRICS:
                a, b0, b1 = np.array(res[(model, stage)][metric]), np.array(base[metric]), np.array(res[(model, prev)][metric])
                row[metric] = {"mean": float(a.mean()), "vs_S0": corrected_interval(a - b0), "vs_prev": corrected_interval(a - b1)}
            rows.append(row)
    return rows


STEPS = ("imputation", "ordinal", "creation", "logscale", "rule")       # the five steps that S1 to S5 add to S0


def _subset_kw(S):
    """Pipeline switches for the subset S of the five steps; returns (stage keywords, drop the very large houses)."""
    return dict(domain="imputation" in S, ordinal="ordinal" in S, create="creation" in S, skew="logscale" in S,
                scaler="standard" if "logscale" in S else None), ("rule" in S)


def _subset_key(S):
    return "+".join(s for s in STEPS if s in S) or "none"


def _subset_config(model, S, X_dev, y_dev, folds):
    with threadpool_limits(limits=1):
        kw, drop = _subset_kw(S)
        r = cross_validate(pipeline_for(kw, LEARNERS[model]()), X_dev, y_dev, folds, drop=drop)
        return {m: [float(v) for v in r[m]] for m in METRICS}


def shapley(values, steps=STEPS):
    """Shapley value of each step per fold. values maps a frozenset of steps to an array of fold errors. A step's
    value is its marginal change v(S + step) - v(S), averaged over all orders in which the steps can be added, that is,
    weighted by |S|! (n - |S| - 1)! / n! over the subsets S that do not contain it; the values sum to v(all) - v(none)."""
    n = len(steps); out = {}
    for step in steps:
        acc = 0.0
        for r in range(n):
            for S in itertools.combinations([t for t in steps if t != step], r):
                S = frozenset(S); w = math.factorial(len(S)) * math.factorial(n - len(S) - 1) / math.factorial(n)
                acc = acc + w * (np.asarray(values[S | {step}], float) - np.asarray(values[S], float))
        out[step] = acc
    return out


def attribution(X_dev, y_dev, folds, res_ladder, n_jobs=N_JOBS):
    """The credit of each step when the order of the steps is not fixed. The ladder adds the steps in one order, so the
    change at a rung is the effect of a step GIVEN the steps before it. Here every one of the 2^5 = 32 combinations of
    the five steps is cross-validated on the same folds (the six rungs of the ladder are six of them and are reused),
    and each step is credited three ways: added first (to the original features), added last (to the other four), and
    averaged over all 120 orders (its Shapley value). Each credit has a corrected interval over the folds."""
    subsets = [frozenset(c) for r in range(len(STEPS) + 1) for c in itertools.combinations(STEPS, r)]
    rungs = {frozenset(STEPS[:i]): stage for i, stage in enumerate(STAGES)}
    jobs = [(model, S) for model in LEARNERS for S in subsets if S not in rungs]
    done = Parallel(n_jobs=n_jobs)(delayed(_subset_config)(m, S, X_dev, y_dev, folds) for m, S in jobs)
    out = {"steps": list(STEPS), "n_subsets": len(subsets), "n_orders": math.factorial(len(STEPS))}
    for model in LEARNERS:
        V = {S: {m: [float(v) for v in res_ladder[(model, stage)][m]] for m in METRICS} for S, stage in rungs.items()}
        V.update({S: r for (mm, S), r in zip(jobs, done) if mm == model})
        full, none = frozenset(STEPS), frozenset()
        rec = {"subsets": {_subset_key(S): V[S] for S in subsets}}
        for metric in METRICS:
            val = {S: np.array(V[S][metric]) for S in subsets}
            phi = shapley(val)
            total = corrected_interval(val[full] - val[none])
            steps = {}
            for step in STEPS:
                steps[step] = {"shapley": corrected_interval(phi[step]), "first": corrected_interval(val[frozenset({step})] - val[none]),
                               "last": corrected_interval(val[full] - val[full - {step}])}
                steps[step]["share_of_total"] = steps[step]["shapley"]["diff"] / total["diff"] if total["diff"] else float("nan")
            rule = frozenset({"rule"})
            rec[metric] = {"none": float(val[none].mean()), "all": float(val[full].mean()), "total": total, "steps": steps,
                           "sum_shapley": float(sum(v.mean() for v in phi.values())),
                           "rule_alone": {"mean": float(val[rule].mean()), **corrected_interval(val[rule] - val[none])},
                           "others_after_rule": corrected_interval(val[full] - val[rule]),
                           "others_without_rule": corrected_interval(val[full - rule] - val[none])}
        out[model] = rec
    return out


def oof(res_entry, n, first_repeat_only=False):
    """One out-of-fold prediction per development house: the mean over the repeats, or the first repeat alone
    (the first N_SPLITS folds partition the development set once, so each prediction then comes from a single model)."""
    s = np.zeros(n); c = np.zeros(n)
    pairs = list(zip(res_entry["pred"], res_entry["te"]))
    for p, te in (pairs[:N_SPLITS] if first_repeat_only else pairs):
        s[te] += p; c[te] += 1
    return s / c


def fit_predict(stage_kw, model, X_tr, y_tr, X_te, drop):
    rows = regular_rows(X_tr, np.arange(len(X_tr))) if drop else np.arange(len(X_tr))
    return pipeline_for(stage_kw, model).fit(X_tr.iloc[rows], y_tr[rows]).predict(X_te)


def _engineered_matrices(X_tr, y_tr, X_te):
    keep = regular_rows(X_tr, np.arange(len(X_tr)))
    prep = make_prep(**ENGINEERED).fit(X_tr.iloc[keep], y_tr[keep])
    M_tr, M_te = prep.transform(X_tr.iloc[keep]), prep.transform(X_te)
    return M_tr.to_numpy(float), y_tr[keep], M_te.to_numpy(float), list(M_tr.columns)


def rfe_cv(X_dev, y_dev, folds):
    """Recursive feature elimination nested in every evaluation fold; the full engineered ridge model on the same folds."""
    rec = []
    for f, (tr, te) in enumerate(folds):
        M_tr, y_tr, M_te, names = _engineered_matrices(X_dev.iloc[tr].reset_index(drop=True), y_dev[tr], X_dev.iloc[te])
        sel = rfe_select(M_tr, y_tr, seed=SEED + f)
        sub = fit_subset(M_tr, y_tr, sel["support"])
        p_full, p_sub = sel["full_model"].predict(M_te), sub.predict(M_te[:, sel["support"]])
        coef = dict(zip(names, sel["full_model"].coef_))
        # Diagnostic: after the log step, the squared living-area column is a copy of log living area. Replace the
        # copy by the square of the standardized log living area (a column that does carry curvature) and refit.
        j, jq = names.index("GrLivArea"), names.index("GrLivArea_sq")
        A_tr, A_te = M_tr.copy(), M_te.copy(); A_tr[:, jq] = M_tr[:, j] ** 2; A_te[:, jq] = M_te[:, j] ** 2
        p_curv = RidgeCV(alphas=ALPHAS).fit(A_tr, y_tr).predict(A_te)
        B_tr, B_te = np.delete(M_tr, jq, axis=1), np.delete(M_te, jq, axis=1)
        p_nodup = RidgeCV(alphas=ALPHAS).fit(B_tr, y_tr).predict(B_te)
        reg = (X_dev.iloc[te]["GrLivArea"] <= OUTLIER_SQFT).to_numpy(); price = np.expm1(y_dev[te])
        rec.append({"fold": f, "p_cols": len(names),
                    "rmsle_full_regular": rmsle(y_dev[te][reg], p_full[reg]), "rmsle_sub_regular": rmsle(y_dev[te][reg], p_sub[reg]),
                    "mae_full_regular": float(np.mean(np.abs(np.expm1(p_full) - price)[reg])), "mae_sub_regular": float(np.mean(np.abs(np.expm1(p_sub) - price)[reg])), "rmsle_curv": rmsle(y_dev[te], p_curv), "rmsle_nodup": rmsle(y_dev[te], p_nodup),
                    "corr_dup": float(np.corrcoef(M_tr[:, j], M_tr[:, jq])[0, 1]), "k_1se": sel["k_1se"], "k_best": sel["k_best"], "alpha_full": sel["alpha_full"], "alpha_sub": float(sub.alpha_),
                    "rmsle_full": rmsle(y_dev[te], p_full), "rmsle_sub": rmsle(y_dev[te], p_sub),
                    "mae_full": dollar_metrics(y_dev[te], p_full)["mae_usd"], "mae_sub": dollar_metrics(y_dev[te], p_sub)["mae_usd"],
                    "selected": [n for n, s in zip(names, sel["support"]) if s], "names": names,
                    "coef": {k: float(coef[k]) for k in SIZE_GROUP + ["OverallQual", "OverallQual_sq", "TotalBath", "HouseAge", "YearBuilt"] if k in coef}})
    d = corrected_interval([r["rmsle_sub"] - r["rmsle_full"] for r in rec])
    dm = corrected_interval([r["mae_sub"] - r["mae_full"] for r in rec])
    universe = set().union(*[set(r["names"]) for r in rec])
    stab = stability([set(r["selected"]) for r in rec], universe)
    created = ["TotalSF", "TotalBath", "HouseAge", "RemodAge", "GarageAge", "TotalPorchSF", "HasPool", "HasGarage", "HasBsmt", "HasFireplace", "Has2ndFlr",
               "Remodeled", "IsNew", "QualxSF", "QualxAge", "GrLivArea_sq", "OverallQual_sq", "MoSold_sin", "MoSold_cos", "RoomsPerArea"]
    summary = {"rmsle_curv": float(np.mean([r["rmsle_curv"] for r in rec])), "rmsle_nodup": float(np.mean([r["rmsle_nodup"] for r in rec])),
               "diff_curv": corrected_interval([r["rmsle_curv"] - r["rmsle_full"] for r in rec]),
               "diff_nodup": corrected_interval([r["rmsle_nodup"] - r["rmsle_full"] for r in rec]),
               "max_abs_diff_nodup": float(max(abs(r["rmsle_nodup"] - r["rmsle_full"]) for r in rec)),
               "corr_dup_min": float(min(r["corr_dup"] for r in rec)), "corr_dup_max": float(max(r["corr_dup"] for r in rec)),
               "rmsle_full": float(np.mean([r["rmsle_full"] for r in rec])), "rmsle_sub": float(np.mean([r["rmsle_sub"] for r in rec])),
               "diff": d, "diff_mae": dm,
               "rmsle_full_regular": float(np.mean([r["rmsle_full_regular"] for r in rec])), "rmsle_sub_regular": float(np.mean([r["rmsle_sub_regular"] for r in rec])),
               "diff_regular": corrected_interval([r["rmsle_sub_regular"] - r["rmsle_full_regular"] for r in rec]),
               "diff_mae_regular": corrected_interval([r["mae_sub_regular"] - r["mae_full_regular"] for r in rec]),
               "k_1se": [r["k_1se"] for r in rec], "k_best": [r["k_best"] for r in rec], "p_cols": [r["p_cols"] for r in rec],
               "k_median": float(np.median([r["k_1se"] for r in rec])), "k_min": int(min(r["k_1se"] for r in rec)), "k_max": int(max(r["k_1se"] for r in rec)),
               "stability": {k: v for k, v in stab.items() if k != "freq"},
               "created_freq": {c: stab["freq"].get(c, 0.0) for c in created},
               "n_created_never": int(sum(stab["freq"].get(c, 0.0) == 0 for c in created)), "n_created_always": int(sum(stab["freq"].get(c, 0.0) == 1 for c in created)),
               "always": sorted(n for n, f in stab["freq"].items() if f == 1)}
    return summary, rec


BOOSTING_GRID = [dict(max_leaf_nodes=leaves, min_samples_leaf=leaf) for leaves in (4, 7, 15, 31) for leaf in (5, 10, 20)]


def _boosting_config(params, stage_kw, drop, X_dev, y_dev, folds):
    with threadpool_limits(limits=1):
        model = HistGradientBoostingRegressor(learning_rate=0.05, max_iter=hgb_model().max_iter, l2_regularization=1.0, random_state=0, **params)
        r = cross_validate(pipeline_for(stage_kw, model), X_dev, y_dev, folds, drop=drop)
        return {m: [float(v) for v in r[m]] for m in METRICS}


def boosting_settings(X_dev, y_dev, folds, res_ladder, n_jobs=N_JOBS):
    """How far do the boosting results depend on its fixed settings (15 leaves, 10 houses per leaf)?

    Twelve settings (4, 7, 15, or 31 leaves; 5, 10, or 20 houses per leaf; everything else as in the paper) are scored
    on the same 10 folds with the engineered features. The best setting is the one with the lowest error on the test
    houses at or below 4,000 sq ft. It is chosen WITH the benefit of the test folds, so its error is an optimistic
    bound for boosting tuned honestly; a comparison that boosting loses even so is safe, and one that it wins is not.
    For that best setting the original features are scored too (does the ladder help a better-tuned boosting?)."""
    res = Parallel(n_jobs=n_jobs)(delayed(_boosting_config)(p, ENGINEERED, True, X_dev, y_dev, folds) for p in BOOSTING_GRID)
    ridge = res_ladder[("ridge", "S5 +outlier removal")]
    grid = []
    for p, r in zip(BOOSTING_GRID, res):
        grid.append(dict(p, rmsle=float(np.mean(r["rmsle"])), rmsle_regular=float(np.mean(r["rmsle_regular"])), mae_regular=float(np.mean(r["mae_regular"])),
                         minus_ridge=corrected_interval(np.array(r["rmsle"]) - np.array(ridge["rmsle"])),
                         minus_ridge_regular=corrected_interval(np.array(r["rmsle_regular"]) - np.array(ridge["rmsle_regular"]))))
    best = int(np.argmin([g["rmsle_regular"] for g in grid])); paper = next(i for i, p in enumerate(BOOSTING_GRID) if p == dict(max_leaf_nodes=15, min_samples_leaf=10))
    orig = _boosting_config(BOOSTING_GRID[best], ORIGINAL, False, X_dev, y_dev, folds)
    check = float(max(abs(a - b) for a, b in zip(res[paper]["rmsle"], res_ladder[("hgb", "S5 +outlier removal")]["rmsle"])))
    return {"grid": grid, "n_settings": len(grid), "best": dict(BOOSTING_GRID[best]), "best_index": best, "paper_index": paper,
            "paper_setting_matches_ladder": check, "range_regular": [float(min(g["rmsle_regular"] for g in grid)), float(max(g["rmsle_regular"] for g in grid))],
            "best_ladder_change": {"orig": float(np.mean(orig["rmsle"])), "eng": grid[best]["rmsle"], "diff": corrected_interval(np.array(res[best]["rmsle"]) - np.array(orig["rmsle"])),
                                   "orig_regular": float(np.mean(orig["rmsle_regular"])), "eng_regular": grid[best]["rmsle_regular"],
                                   "diff_regular": corrected_interval(np.array(res[best]["rmsle_regular"]) - np.array(orig["rmsle_regular"]))}}
