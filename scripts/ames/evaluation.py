"""CRISP-DM phase 5, Evaluation: tests of the modeling results beyond the cross-validation that produced them.

holdout(), rfe_holdout()         one refit on the development set, scored on the hold-out set
leak_controls()                  what fitting a step outside the folds would have done to the estimates
negative_control()               prices shuffled among houses: no pipeline may predict them
collinearity(), importance()     what many related features do to coefficients and to importance scores
power()                          what one hold-out set of this size can detect
partitions()                     the whole analysis on 100 new partitions (reproducibility)
temporal(), grouped(), segments()   later years, neighborhoods held out whole, kinds of sale (generalizability)

Scopes. Every analysis records its errors on all test houses and ("regular") on the test houses at or below 4,000 sq ft.
"""
import numpy as np
from joblib import Parallel, delayed
from scipy import stats
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold, KFold
from threadpoolctl import threadpool_limits

from .config import SEED, N_SPLITS, N_PARTITIONS, N_TIME_REFERENCE, N_GROUP_REPEATS, OUTLIER_SQFT, N_JOBS
from .data import stratified_split, permutation_split, regular_rows
from .metrics import rmsle, dollar_metrics, cross_validate, corrected_interval, bootstrap_diff
from .preparation import ENGINEERED, ORIGINAL, make_prep, pipeline_for, ridge_model
from .selection import rfe_select, fit_subset, ALPHAS
from .modeling import LEARNERS, SIZE_GROUP, fit_predict, oof, _engineered_matrices


def holdout(X_dev, y_dev, X_hold, y_hold):
    """Refit on the development set, score once on the hold-out set (original against engineered, both learners)."""
    pred, out = {}, {}
    for model, mk in LEARNERS.items():
        for label, kw, drop in (("original", ORIGINAL, False), ("engineered", ENGINEERED, True)):
            pred[(model, label)] = fit_predict(kw, mk(), X_dev, y_dev, X_hold, drop)
            out[f"{model} | {label}"] = dollar_metrics(y_hold, pred[(model, label)])
    diffs = {"ridge_eng_minus_orig": bootstrap_diff(y_hold, pred[("ridge", "engineered")], pred[("ridge", "original")]),
             "hgb_eng_minus_orig": bootstrap_diff(y_hold, pred[("hgb", "engineered")], pred[("hgb", "original")]),
             "hgb_minus_ridge_eng": bootstrap_diff(y_hold, pred[("hgb", "engineered")], pred[("ridge", "engineered")])}
    res = y_hold - pred[("ridge", "engineered")]; j = int(np.argmax(np.abs(res)))
    worst = {"position": j, "resid_log": float(res[j]), "price": float(np.expm1(y_hold[j])), "pred": float(np.expm1(pred[("ridge", "engineered")][j])),
             "condition": str(X_hold["SaleCondition"].iloc[j])}
    return out, diffs, pred, worst


def rfe_holdout(X_dev, y_dev, X_hold, y_hold, seed=SEED):
    M_tr, y_tr, M_te, names = _engineered_matrices(X_dev, y_dev, X_hold)
    sel = rfe_select(M_tr, y_tr, seed=seed)
    sub = fit_subset(M_tr, y_tr, sel["support"])
    p_full, p_sub = sel["full_model"].predict(M_te), sub.predict(M_te[:, sel["support"]])
    reg = (X_hold["GrLivArea"] <= OUTLIER_SQFT).to_numpy()
    return {"k_1se": sel["k_1se"], "k_best": sel["k_best"], "p_cols": len(names), "full": dollar_metrics(y_hold, p_full), "sub": dollar_metrics(y_hold, p_sub),
            "full_regular": rmsle(y_hold[reg], p_full[reg]), "sub_regular": rmsle(y_hold[reg], p_sub[reg]),
            "diff": bootstrap_diff(y_hold, p_sub, p_full), "alpha_full": sel["alpha_full"], "alpha_sub": float(sub.alpha_),
            "selected": [n for n, s in zip(names, sel["support"]) if s], "path": sel["path"]}, (M_tr, y_tr, M_te, names, sel, sub)


def _one_partition(idx_dev, idx_hold, X, y_log, seed):
    with threadpool_limits(limits=1):
        X_dev, X_hold = X.iloc[idx_dev].reset_index(drop=True), X.iloc[idx_hold].reset_index(drop=True)
        y_dev, y_hold = y_log[idx_dev], y_log[idx_hold]
        out = {"seed": int(seed), "n_giant_hold": int((X_hold["GrLivArea"] > OUTLIER_SQFT).sum())}
        reg = (X_hold["GrLivArea"] <= OUTLIER_SQFT).to_numpy(); price = np.expm1(y_hold)
        def record(name, p):
            m = dollar_metrics(y_hold, p)
            out[name] = m["rmsle"]; out[name + "_mae"] = m["mae_usd"]
            out[name + "_regular"] = rmsle(y_hold[reg], p[reg]); out[name + "_mae_regular"] = float(np.mean(np.abs(np.expm1(p) - price)[reg]))
        for model, mk in LEARNERS.items():
            for label, kw, drop in (("orig", ORIGINAL, False), ("eng", ENGINEERED, True)):
                record(f"{model}_{label}", fit_predict(kw, mk(), X_dev, y_dev, X_hold, drop))
        record("ridge_origrule", fit_predict(ORIGINAL, ridge_model(), X_dev, y_dev, X_hold, True))     # original features, same outlier rule
        r, _ = rfe_holdout(X_dev, y_dev, X_hold, y_hold, seed=SEED)
        out["rfe"] = r["sub"]["rmsle"]; out["rfe_mae"] = r["sub"]["mae_usd"]; out["rfe_k"] = r["k_1se"]; out["ridge_eng_check"] = r["full"]["rmsle"]
        out["rfe_regular"] = r["sub_regular"]
        return out


def partitions(X, y_price, y_log, n=N_PARTITIONS, n_jobs=N_JOBS):
    """The whole study repeated on n new random development/hold-out partitions (seeds 1 to n, same stratified rule),
    plus the Assignment 3 partition (seed 7255) and the partition that Assignment 5 rebuilt, for reference."""
    y = np.asarray(y_log)
    jobs = [("new", s, *stratified_split(y_price, seed=s)) for s in range(1, n + 1)]
    ref = [("A3", SEED, *stratified_split(y_price, seed=SEED)), ("A5", SEED, *permutation_split(len(X), seed=SEED))]
    res = Parallel(n_jobs=n_jobs)(delayed(_one_partition)(dev, hold, X, y, s) for _, s, dev, hold in jobs + ref)
    new, a3, a5 = res[:n], res[n], res[n + 1]
    D = {"ridge_eng_minus_orig": ("ridge_eng", "ridge_orig"), "hgb_eng_minus_orig": ("hgb_eng", "hgb_orig"), "rfe_minus_full": ("rfe", "ridge_eng"),
         "hgb_minus_ridge_eng": ("hgb_eng", "ridge_eng"), "hgb_minus_ridge_orig": ("hgb_orig", "ridge_orig")}
    summ = {}
    for name, (a, b) in D.items():
        d = np.array([r[a] - r[b] for r in new])
        dm = np.array([r[a + "_mae"] - r[b + "_mae"] for r in new])
        d2 = np.array([r[a] ** 2 - r[b] ** 2 for r in new])
        d2_reg = np.array([r[a] ** 2 - r[b] ** 2 for r in new if r["n_giant_hold"] == 0])
        summ[name] = {"mse_mean": float(d2.mean()), "mse_sd": float(d2.std(ddof=1)), "mse_sd_no_giant": float(d2_reg.std(ddof=1)) if len(d2_reg) > 1 else None,
                      "mse_mean_no_giant": float(d2_reg.mean()) if len(d2_reg) else None,
                      "n_below_zero_no_giant": int(sum(r[a] - r[b] < 0 for r in new if r["n_giant_hold"] == 0)),
                      "mean_no_giant": float(np.mean([r[a] - r[b] for r in new if r["n_giant_hold"] == 0])) if len(d2_reg) else None,
                      "mean": float(d.mean()), "sd": float(d.std(ddof=1)), "q025": float(np.quantile(d, 0.025)), "q50": float(np.median(d)), "q975": float(np.quantile(d, 0.975)),
                      "n_below_zero": int((d < 0).sum()), "share_below_zero": float((d < 0).mean()), "mae_mean": float(dm.mean()), "mae_n_below_zero": int((dm < 0).sum()),
                      "a3": float(a3[a] - a3[b]), "a5": float(a5[a] - a5[b]),
                      "a3_percentile": float((d < a3[a] - a3[b]).mean()), "a5_percentile": float((d < a5[a] - a5[b]).mean()), "values": [float(v) for v in d]}
    level = {k: {"mean": float(np.mean([r[k] for r in new])), "sd": float(np.std([r[k] for r in new], ddof=1)), "min": float(np.min([r[k] for r in new])),
                 "max": float(np.max([r[k] for r in new])), "a3": float(a3[k]), "a5": float(a5[k])} for k in ("ridge_orig", "ridge_eng", "hgb_orig", "hgb_eng", "rfe")}
    with_giant = [r for r in new if r["n_giant_hold"] > 0]; without = [r for r in new if r["n_giant_hold"] == 0]
    giant = {"n_with": len(with_giant), "n_without": len(without),
             "ridge_eng_minus_orig_with": float(np.mean([r["ridge_eng"] - r["ridge_orig"] for r in with_giant])) if with_giant else None,
             "ridge_eng_minus_orig_without": float(np.mean([r["ridge_eng"] - r["ridge_orig"] for r in without])) if without else None,
             "n_below_zero_without": int(sum(r["ridge_eng"] - r["ridge_orig"] < 0 for r in without)),
             "ridge_eng_with": float(np.mean([r["ridge_eng"] for r in with_giant])) if with_giant else None,
             "ridge_eng_without": float(np.mean([r["ridge_eng"] for r in without])) if without else None}
    for k in ("ridge_orig", "ridge_eng", "hgb_orig", "hgb_eng", "rfe"):
        giant[k + "_with"] = float(np.mean([r[k] for r in with_giant])) if with_giant else None
        giant[k + "_without"] = float(np.mean([r[k] for r in without])) if without else None
        giant[k + "_without_min"] = float(np.min([r[k] for r in without])) if without else None
        giant[k + "_without_max"] = float(np.max([r[k] for r in without])) if without else None
    giant["counts"] = {str(c): int(sum(r["n_giant_hold"] == c for r in new)) for c in range(5)}
    best = [min(("ridge_orig", "ridge_eng", "hgb_orig", "hgb_eng"), key=lambda k: r[k]) for r in new]
    giant["best_model_counts"] = {k: int(best.count(k)) for k in ("ridge_orig", "ridge_eng", "hgb_orig", "hgb_eng")}
    giant["best_model_counts_without"] = {k: int(sum(b == k for b, r in zip(best, new) if r["n_giant_hold"] == 0)) for k in ("ridge_orig", "ridge_eng", "hgb_orig", "hgb_eng")}
    # the same comparisons on the hold-out houses at or below 4,000 sq ft, and the engineered pipeline against the
    # original features with the same outlier rule (what the feature steps add beyond dropping four training rows)
    D2 = dict(D, ridge_eng_minus_origrule=("ridge_eng", "ridge_origrule"), ridge_origrule_minus_orig=("ridge_origrule", "ridge_orig"))
    scoped = {}
    for scope, suffix in (("all", ""), ("regular", "_regular")):
        scoped[scope] = {}
        for name, (a, b) in D2.items():
            d = np.array([r[a + suffix] - r[b + suffix] for r in new])
            scoped[scope][name] = {"mean": float(d.mean()), "sd": float(d.std(ddof=1)), "min": float(d.min()), "max": float(d.max()),
                                   "n_below_zero": int((d < 0).sum()), "n_above_zero": int((d > 0).sum()),
                                   "a3": float(a3[a + suffix] - a3[b + suffix]), "values": [float(v) for v in d]}
        scoped[scope]["levels"] = {k: float(np.mean([r[k + suffix] for r in new])) for k in ("ridge_orig", "ridge_origrule", "ridge_eng", "hgb_orig", "hgb_eng", "rfe")}
    scoped["mae_regular"] = {name: {"mean": float(np.mean([r[a + "_mae_regular"] - r[b + "_mae_regular"] for r in new])),
                                    "n_below_zero": int(sum(r[a + "_mae_regular"] - r[b + "_mae_regular"] < 0 for r in new))}
                             for name, (a, b) in D2.items() if name != "rfe_minus_full"}
    return {"n": n, "differences": summ, "levels": level, "giant": giant, "rfe_k": [r["rfe_k"] for r in new], "rfe_k_median": float(np.median([r["rfe_k"] for r in new])),
            "a3": a3, "a5": a5, "max_check": float(max(abs(r["ridge_eng"] - r["ridge_eng_check"]) for r in res)), "runs": new, "scoped": scoped}


def power(res_ladder, X_dev, y_dev, n_hold=292):
    """How many hold-out houses would a paired comparison of two models need?

    For each development house, d = (squared log error of model a) - (squared log error of model b), from
    out-of-fold predictions of the first repeat. With mean m and standard deviation s of d, the mean difference on a
    hold-out set of n houses has standard error s / sqrt(n), and a two-sided test at the .05 level reaches 80% power
    at n = ((1.960 + 0.842) s / m)^2. Reported for all houses and for the houses at or below 4,000 sq ft."""
    n = len(y_dev); out = {}
    regular = (X_dev["GrLivArea"] <= OUTLIER_SQFT).to_numpy()
    pairs = {"ridge_eng_vs_orig": (("ridge", "S5 +outlier removal"), ("ridge", "S0 original")),
             "hgb_eng_vs_orig": (("hgb", "S5 +outlier removal"), ("hgb", "S0 original")),
             "hgb_vs_ridge_eng": (("hgb", "S5 +outlier removal"), ("ridge", "S5 +outlier removal")),
             "hgb_vs_ridge_orig": (("hgb", "S0 original"), ("ridge", "S0 original"))}
    for name, (a, b) in pairs.items():
        la = (y_dev - oof(res_ladder[a], n, first_repeat_only=True)) ** 2
        lb = (y_dev - oof(res_ladder[b], n, first_repeat_only=True)) ** 2
        out[name] = {}
        for scope, mask in (("all", np.ones(n, bool)), ("regular", regular)):
            d = (la - lb)[mask]; m, s = float(d.mean()), float(d.std(ddof=1))
            se = s / np.sqrt(n_hold); z = abs(m) / se
            out[name][scope] = {"n_houses": int(mask.sum()), "mean_diff_mse": m, "sd_diff": s, "se_at_n_hold": float(se), "z_at_n_hold": float(z),
                                "power_at_n_hold": float(stats.norm.cdf(z - 1.959964) + stats.norm.cdf(-z - 1.959964)),
                                "prob_same_sign_at_n_hold": float(stats.norm.cdf(z)),
                                "n_for_80pct_power": float(((1.959964 + 0.841621) * s / abs(m)) ** 2) if m != 0 else float("inf"),
                                "mse_a": float(la[mask].mean()), "mse_b": float(lb[mask].mean()),
                                "share_sq_error_top4": float(np.sort(la[mask])[-4:].sum() / la[mask].sum())}
    return out


def temporal(X, y_log, n_ref=N_TIME_REFERENCE, n_jobs=N_JOBS):
    """Train on the sales of 2006 to 2008, test on those of 2009 and 2010; compare with random splits of the same sizes.

    The four houses above 4,000 sq ft were all sold in 2007 and 2008, so the test part of the split by year contains
    none of them, while most random splits put at least one into their test part. Errors are therefore also recorded
    on the test houses at or below 4,000 sq ft ("regular"), which makes the random splits comparable with the split by
    year; the comparison on all test houses is kept for reference."""
    y = np.asarray(y_log)
    tr, te = np.where(X["YrSold"] <= 2008)[0], np.where(X["YrSold"] >= 2009)[0]
    giant = (X["GrLivArea"] > OUTLIER_SQFT).to_numpy()
    out = {"n_train": int(len(tr)), "n_test": int(len(te)), "n_giant_train": int(giant[tr].sum()), "n_giant_test": int(giant[te].sum())}
    def score(tr_, te_):
        with threadpool_limits(limits=1):
            Xa, Xb = X.iloc[tr_].reset_index(drop=True), X.iloc[te_].reset_index(drop=True)
            res = {}
            for model, mk in LEARNERS.items():
                for label, kw, drop in (("orig", ORIGINAL, False), ("eng", ENGINEERED, True)):
                    p = fit_predict(kw, mk(), Xa, y[tr_], Xb, drop); reg = ~giant[te_]
                    res[f"{model}_{label}"] = dict(dollar_metrics(y[te_], p), rmsle_regular=rmsle(y[te_][reg], p[reg]), n_giant_test=int(giant[te_].sum()))
            return res
    out["by_time"] = score(tr, te)
    def ref(seed):
        perm = np.random.default_rng(seed).permutation(len(X))
        return score(np.sort(perm[:len(tr)]), np.sort(perm[len(tr):]))
    R = Parallel(n_jobs=n_jobs)(delayed(ref)(s) for s in range(1, n_ref + 1))
    out["reference"] = {}
    for k in out["by_time"]:
        v = np.array([r[k]["rmsle"] for r in R]); b = np.array([r[k]["bias_log"] for r in R]); t = out["by_time"][k]["rmsle"]
        out["reference"][k] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)), "min": float(v.min()), "max": float(v.max()), "share_at_or_above_time": float((v >= t).mean()),
                               "n_at_or_above_time": int((v >= t).sum()), "z": float((t - v.mean()) / v.std(ddof=1)), "bias_mean": float(b.mean()), "bias_sd": float(b.std(ddof=1))}
        vr = np.array([r[k]["rmsle_regular"] for r in R]); t_reg = out["by_time"][k]["rmsle_regular"]; ng = np.array([r[k]["n_giant_test"] for r in R])
        out["reference"][k]["regular"] = {"mean": float(vr.mean()), "sd": float(vr.std(ddof=1)), "min": float(vr.min()), "max": float(vr.max()),
                                          "n_at_or_above_time": int((vr >= t_reg).sum()), "z": float((t_reg - vr.mean()) / vr.std(ddof=1)),
                                          "ratio_time_to_mean": float(t_reg / vr.mean()), "n_ref_with_giant_in_test": int((ng > 0).sum()),
                                          "mean_all_scope_without_giant": float(v[ng == 0].mean()) if (ng == 0).any() else None,
                                          "n_at_or_above_time_without_giant": int((v[ng == 0] >= t).sum()), "n_without_giant": int((ng == 0).sum())}
    out["n_ref"] = n_ref
    d_time = out["by_time"]["ridge_eng"]["rmsle"] - out["by_time"]["ridge_orig"]["rmsle"]
    d_ref = np.array([r["ridge_eng"]["rmsle"] - r["ridge_orig"]["rmsle"] for r in R])
    out["gain_ridge"] = {"by_time": float(d_time), "ref_mean": float(d_ref.mean()), "ref_sd": float(d_ref.std(ddof=1)), "ref_n_below_zero": int((d_ref < 0).sum())}
    d_time = out["by_time"]["hgb_eng"]["rmsle"] - out["by_time"]["hgb_orig"]["rmsle"]
    d_ref = np.array([r["hgb_eng"]["rmsle"] - r["hgb_orig"]["rmsle"] for r in R])
    out["gain_hgb"] = {"by_time": float(d_time), "ref_mean": float(d_ref.mean()), "ref_sd": float(d_ref.std(ddof=1)), "ref_n_below_zero": int((d_ref < 0).sum())}
    return out


def _grouped_config(kind, rep, model, label, X, y):
    """Pooled error of one learner and feature set under one partition into five folds: by neighborhood (whole
    neighborhoods held out together) or at random. rep indexes the partition (the seed is SEED + rep)."""
    with threadpool_limits(limits=1):
        kw, drop = (ORIGINAL, False) if label == "orig" else (ENGINEERED, True)
        if kind == "by_neighborhood":
            folds = list(GroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED + rep).split(X, y, groups=X["Neighborhood"]))
        else:
            folds = list(KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED + rep).split(X))
        r = cross_validate(pipeline_for(kw, LEARNERS[model]()), X, y, folds, drop=drop)
        p = np.zeros(len(y))
        for pr, te in zip(r["pred"], r["te"]):
            p[te] = pr
        reg = (X["GrLivArea"] <= OUTLIER_SQFT).to_numpy()
        return {"kind": kind, "rep": rep, "model": model, "label": label, "rmsle_pooled": rmsle(y, p), "mae_usd": dollar_metrics(y, p)["mae_usd"],
                "rmsle_pooled_regular": rmsle(y[reg], p[reg]), "mae_regular": float(np.mean(np.abs(np.expm1(p) - np.expm1(y))[reg])),
                "fold_sizes": [int(len(te)) for _, te in folds],
                "groups_per_fold": [int(X.iloc[te]["Neighborhood"].nunique()) for _, te in folds]}


def grouped(X, y_log, n_rep=N_GROUP_REPEATS, n_jobs=N_JOBS):
    """Transfer to neighborhoods that the model has not seen. Five folds that hold out whole neighborhoods, against
    five random folds, each repeated n_rep times with different partitions; all 1,460 houses are predicted once in
    every repetition, and the pooled error of each repetition is recorded."""
    y = np.asarray(y_log)
    jobs = [(kind, rep, model, label) for kind in ("by_neighborhood", "random") for rep in range(n_rep) for model in LEARNERS for label in ("orig", "eng")]
    res = Parallel(n_jobs=n_jobs)(delayed(_grouped_config)(k, r, m, l, X, y) for k, r, m, l in jobs)
    out = {"n_rep": n_rep, "n_neighborhoods": int(X["Neighborhood"].nunique())}
    for model in LEARNERS:
        for label in ("orig", "eng"):
            key = f"{model}_{label}"; out[key] = {}
            for kind in ("by_neighborhood", "random"):
                v = np.array([r["rmsle_pooled"] for r in res if r["kind"] == kind and r["model"] == model and r["label"] == label])
                m = np.array([r["mae_usd"] for r in res if r["kind"] == kind and r["model"] == model and r["label"] == label])
                out[key][kind] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)), "min": float(v.min()), "max": float(v.max()),
                                  "mae_mean": float(m.mean()), "values": [float(x) for x in v]}
            g, r_ = np.array(out[key]["by_neighborhood"]["values"]), np.array(out[key]["random"]["values"])
            out[key]["ratio_of_means"] = float(g.mean() / r_.mean()); out[key]["diff_of_means"] = float(g.mean() - r_.mean())
            out[key]["n_grouped_above_random_max"] = int((g > r_.max()).sum()); out[key]["n_grouped_above_random_mean"] = int((g > r_.mean()).sum())
            out[key]["mae_diff"] = float(out[key]["by_neighborhood"]["mae_mean"] - out[key]["random"]["mae_mean"])
            reg = {}
            for kind in ("by_neighborhood", "random"):
                vr = np.array([r["rmsle_pooled_regular"] for r in res if r["kind"] == kind and r["model"] == model and r["label"] == label])
                mr = np.array([r["mae_regular"] for r in res if r["kind"] == kind and r["model"] == model and r["label"] == label])
                reg[kind] = {"mean": float(vr.mean()), "sd": float(vr.std(ddof=1)), "min": float(vr.min()), "max": float(vr.max()), "mae_mean": float(mr.mean()), "values": [float(x) for x in vr]}
            reg["ratio_of_means"] = reg["by_neighborhood"]["mean"] / reg["random"]["mean"]
            reg["mae_ratio"] = reg["by_neighborhood"]["mae_mean"] / reg["random"]["mae_mean"]
            reg["n_grouped_above_random_max"] = int((np.array(reg["by_neighborhood"]["values"]) > reg["random"]["max"]).sum())
            out[key]["regular"] = reg
    first = next(r for r in res if r["kind"] == "by_neighborhood")
    out["example_fold_sizes"] = first["fold_sizes"]; out["example_groups_per_fold"] = first["groups_per_fold"]
    sizes = [n for r in res if r["kind"] == "by_neighborhood" and r["model"] == "ridge" and r["label"] == "eng" for n in r["fold_sizes"]]
    out["fold_size_min"] = int(min(sizes)); out["fold_size_max"] = int(max(sizes))
    return out


def segments(res_ladder, X_dev, y_dev):
    """Errors of the out-of-fold predictions by kind of sale, age, and price: where the models are less accurate."""
    n = len(y_dev)
    P = {"ridge_orig": oof(res_ladder[("ridge", "S0 original")], n), "ridge_eng": oof(res_ladder[("ridge", "S5 +outlier removal")], n),
         "hgb_orig": oof(res_ladder[("hgb", "S0 original")], n), "hgb_eng": oof(res_ladder[("hgb", "S5 +outlier removal")], n)}
    price = np.expm1(y_dev); t1, t2 = np.quantile(price, [1 / 3, 2 / 3])
    small = (X_dev["GrLivArea"] <= OUTLIER_SQFT).to_numpy()
    masks = {"all": np.ones(n, bool), "normal_sale": (X_dev["SaleCondition"] == "Normal").to_numpy(), "other_sale": (X_dev["SaleCondition"] != "Normal").to_numpy(),
             "normal_sale_regular": (X_dev["SaleCondition"] == "Normal").to_numpy() & small, "other_sale_regular": (X_dev["SaleCondition"] != "Normal").to_numpy() & small,
             "family_sale": (X_dev["SaleCondition"] == "Family").to_numpy(),
             "partial_sale": (X_dev["SaleCondition"] == "Partial").to_numpy(), "abnormal_sale": (X_dev["SaleCondition"] == "Abnorml").to_numpy(),
             "built_before_1940": (X_dev["YearBuilt"] < 1940).to_numpy(), "built_1940_or_later": (X_dev["YearBuilt"] >= 1940).to_numpy(),
             "price_low": price <= t1, "price_mid": (price > t1) & (price <= t2), "price_high": price > t2,
             "regular_size": (X_dev["GrLivArea"] <= OUTLIER_SQFT).to_numpy()}
    out = {"n": {k: int(m.sum()) for k, m in masks.items()}, "price_terciles": [float(t1), float(t2)]}
    for k, p in P.items():
        out[k] = {s: {"rmsle": rmsle(y_dev[m], p[m]), "bias_log": float(np.mean(p[m] - y_dev[m])), "mae_usd": float(np.mean(np.abs(np.expm1(p[m]) - price[m])))} for s, m in masks.items()}
    out["ratio_other_to_normal"] = {k: out[k]["other_sale"]["rmsle"] / out[k]["normal_sale"]["rmsle"] for k in P}
    out["ratio_other_to_normal_regular"] = {k: out[k]["other_sale_regular"]["rmsle"] / out[k]["normal_sale_regular"]["rmsle"] for k in P}
    out["share_sq_error_other_sale_regular"] = {k: float(((y_dev - p) ** 2)[masks["other_sale_regular"]].sum() / ((y_dev - p) ** 2)[small].sum()) for k, p in P.items()}
    out["share_houses_other_sale_regular"] = float(masks["other_sale_regular"].sum() / small.sum())
    out["sale_conditions"] = {str(k): int(v) for k, v in X_dev["SaleCondition"].value_counts().items()}
    out["giant_conditions"] = [str(v) for v in X_dev.loc[~small, "SaleCondition"]]
    out["ratio_old_to_new"] = {k: out[k]["built_before_1940"]["rmsle"] / out[k]["built_1940_or_later"]["rmsle"] for k in P}
    out["gain_ridge"] = {s: out["ridge_eng"][s]["rmsle"] - out["ridge_orig"][s]["rmsle"] for s in masks}
    out["gain_hgb"] = {s: out["hgb_eng"][s]["rmsle"] - out["hgb_orig"][s]["rmsle"] for s in masks}
    # share of the total squared error that comes from the sales that are not normal
    se = (y_dev - P["ridge_eng"]) ** 2
    out["share_sq_error_other_sale"] = float(se[masks["other_sale"]].sum() / se.sum()); out["share_houses_other_sale"] = float(masks["other_sale"].mean())
    giant = ~masks["regular_size"]
    out["n_giant"] = int(giant.sum()); out["share_houses_giant"] = float(giant.mean())
    out["share_sq_error_giant"] = {k: float(((y_dev - p) ** 2)[giant].sum() / ((y_dev - p) ** 2).sum()) for k, p in P.items()}
    out["giant_rows"] = [{"price": float(price[i]), **{k: float(np.expm1(p[i])) for k, p in P.items()}} for i in np.where(giant)[0]]
    return out


def collinearity(M_tr, names, alpha):
    """What 251 overlapping columns amount to: effective degrees of freedom of the ridge fit, the condition number, and
    variance inflation factors of the floor-area columns (the share of each column that the others do not reproduce)."""
    Mc = M_tr - M_tr.mean(axis=0)
    d = np.linalg.svd(Mc, compute_uv=False)
    out = {"p": int(M_tr.shape[1]), "n": int(M_tr.shape[0]), "alpha": float(alpha), "df_ridge": float(np.sum(d ** 2 / (d ** 2 + alpha))),
           "rank": int(np.sum(d > d[0] * 1e-10)), "condition_number": float(d[0] / d[d > d[0] * 1e-10][-1]),
           "n_components_95": int(np.searchsorted(np.cumsum(d ** 2) / np.sum(d ** 2), 0.95) + 1), "vif": {}, "r2_on_others": {}}
    for c in SIZE_GROUP + ["OverallQual", "OverallQual_sq"]:
        j = names.index(c); others = np.delete(Mc, j, axis=1)
        fit = others @ np.linalg.lstsq(others, Mc[:, j], rcond=None)[0]
        r2 = 1 - np.sum((Mc[:, j] - fit) ** 2) / np.sum(Mc[:, j] ** 2)
        out["r2_on_others"][c] = float(r2); out["vif"][c] = float(1 / (1 - r2))
    sd = M_tr.std(axis=0); live = np.where(sd > 0)[0]
    Call = np.corrcoef(M_tr[:, live].T); iu = np.triu_indices(len(live), 1)
    hit = np.where(np.abs(Call[iu]) >= 0.99)[0]
    out["near_duplicates"] = sorted(([names[live[iu[0][h]]], names[live[iu[1][h]]], float(Call[iu][h])] for h in hit), key=lambda t: -abs(t[2]))
    out["n_near_duplicates"] = len(out["near_duplicates"]); out["n_constant_columns"] = int((sd == 0).sum())
    out["n_pairs_above_080"] = int((np.abs(Call[iu]) >= 0.80).sum())
    C = np.corrcoef(M_tr[:, [names.index(c) for c in SIZE_GROUP]].T)
    out["size_group_corr_min"] = float(C[np.triu_indices(len(SIZE_GROUP), 1)].min()); out["size_group_corr_max"] = float(C[np.triu_indices(len(SIZE_GROUP), 1)].max())
    out["size_group_corr_median"] = float(np.median(C[np.triu_indices(len(SIZE_GROUP), 1)]))
    return out


def importance(M_tr, y_tr, M_te, y_te, names, full_model, n_repeats=50, seed=SEED):
    """Predictive importance is not an independent effect. Permutation importance of each floor-area column alone and of
    the seven together on the hold-out set; the coefficient of living area with and without its three constructed
    relatives; and the same coefficient across the cross-validation folds (reported by rfe_cv)."""
    rng = np.random.default_rng(seed); base = rmsle(y_te, full_model.predict(M_te)); idx = [names.index(c) for c in SIZE_GROUP]
    def permuted(cols):
        inc = []
        for _ in range(n_repeats):
            perm = rng.permutation(len(M_te)); Mp = M_te.copy(); Mp[:, cols] = M_te[np.ix_(perm, cols)]
            inc.append(rmsle(y_te, full_model.predict(Mp)) - base)
        return float(np.mean(inc)), float(np.std(inc, ddof=1))
    single = {c: permuted([j]) for c, j in zip(SIZE_GROUP, idx)}
    joint = permuted(idx)
    coef = dict(zip(names, full_model.coef_))
    out = {"base_rmsle": base, "single": {c: {"mean": v[0], "sd": v[1]} for c, v in single.items()}, "sum_single": float(sum(v[0] for v in single.values())),
           "joint": {"mean": joint[0], "sd": joint[1]}, "joint_over_sum": joint[0] / sum(v[0] for v in single.values()),
           "coef": {c: float(coef[c]) for c in SIZE_GROUP + ["OverallQual", "OverallQual_sq"]}, "n_repeats": n_repeats}
    # the coefficient of living area with and without its constructed relatives (TotalSF, QualxSF, GrLivArea_sq)
    drop = [names.index(c) for c in ("TotalSF", "QualxSF", "GrLivArea_sq")]; keep = [j for j in range(len(names)) if j not in drop]
    m2 = RidgeCV(alphas=ALPHAS).fit(M_tr[:, keep], y_tr); names2 = [names[j] for j in keep]
    out["without_relatives"] = {"coef_GrLivArea": float(m2.coef_[names2.index("GrLivArea")]), "rmsle": rmsle(y_te, m2.predict(M_te[:, keep])), "alpha": float(m2.alpha_)}
    out["with_relatives"] = {"coef_GrLivArea": float(coef["GrLivArea"]), "rmsle": base, "alpha": float(full_model.alpha_)}
    keep1 = [j for j in range(len(names)) if names[j] != "GrLivArea_sq"]; names1 = [names[j] for j in keep1]
    m1 = RidgeCV(alphas=ALPHAS).fit(M_tr[:, keep1], y_tr); p1 = m1.predict(M_te[:, keep1])
    out["without_duplicate"] = {"coef_GrLivArea": float(m1.coef_[names1.index("GrLivArea")]), "rmsle": rmsle(y_te, p1), "alpha": float(m1.alpha_),
                                "max_abs_change_in_prediction": float(np.max(np.abs(p1 - full_model.predict(M_te)))),
                                "max_pct_change_in_price": float(np.max(np.abs(np.expm1(p1) / np.expm1(full_model.predict(M_te)) - 1)))}
    out["coef_sum_duplicates"] = float(coef["GrLivArea"] + coef["GrLivArea_sq"])
    out["coef_ratio"] = out["with_relatives"]["coef_GrLivArea"] / out["without_relatives"]["coef_GrLivArea"]
    # ranking of the 251 columns by absolute standardized coefficient and by single-column permutation importance
    absrank = {n: r + 1 for r, n in enumerate(sorted(names, key=lambda n: -abs(coef[n])))}
    out["coef_rank"] = {c: absrank[c] for c in SIZE_GROUP + ["OverallQual"]}
    out["top10_by_coef"] = sorted(names, key=lambda n: -abs(coef[n]))[:10]
    top = out["top10_by_coef"][0]; col = M_tr[:, names.index(top)]
    out["top1"] = {"name": top, "coef": float(coef[top]), "is_indicator": bool(set(np.unique(col)) <= {0.0, 1.0}), "n_rows_equal_1": int((col == 1).sum()), "n_rows": int(len(col))}
    out["n_indicators_in_top10"] = int(sum(set(np.unique(M_tr[:, names.index(n)])) <= {0.0, 1.0} for n in out["top10_by_coef"]))
    return out


def leak_controls(X_dev, y_dev, folds, rfe_rec):
    """What a step fitted OUTSIDE the folds would have done to the estimates (the practice the paper argues against).

    (a) Preprocessing: the engineered preprocessing (medians, category lists, skewness, scaling constants) is fitted
        once on all development rows, and only the ridge model is refitted in the folds. None of these constants uses
        the price, so the leak is of the mild kind.
    (b) Selection: the columns are selected once by recursive feature elimination on all development rows, and the
        reduced model is then scored by the same folds. The selection has seen the prices of every test fold.
    Both are compared with the nested versions on the same folds (rfe_rec holds the nested results of rfe_cv)."""
    keep = regular_rows(X_dev, np.arange(len(X_dev)))
    prep = make_prep(**ENGINEERED).fit(X_dev.iloc[keep], y_dev[keep])
    M_all = prep.transform(X_dev); names_all = list(M_all.columns); M = M_all.to_numpy(float)
    sel = rfe_select(M[keep], y_dev[keep], seed=SEED)
    chosen = [n for n, k in zip(names_all, sel["support"]) if k]
    rec = []
    for f, (tr, te) in enumerate(folds):
        tr2 = regular_rows(X_dev, tr); reg = (X_dev.iloc[te]["GrLivArea"] <= OUTLIER_SQFT).to_numpy()
        p_pre = RidgeCV(alphas=ALPHAS).fit(M[tr2], y_dev[tr2]).predict(M[te])                       # (a) preprocessing fitted on all rows
        M_tr, y_tr, M_te, names = _engineered_matrices(X_dev.iloc[tr].reset_index(drop=True), y_dev[tr], X_dev.iloc[te])
        idx = [names.index(n) for n in chosen if n in names]
        p_sel = RidgeCV(alphas=ALPHAS).fit(M_tr[:, idx], y_tr).predict(M_te[:, idx])                # (b) selection made on all rows
        rec.append({"pre": rmsle(y_dev[te], p_pre), "pre_regular": rmsle(y_dev[te][reg], p_pre[reg]),
                    "sel": rmsle(y_dev[te], p_sel), "sel_regular": rmsle(y_dev[te][reg], p_sel[reg]), "n_chosen_present": len(idx)})
    nested = {"full": [r["rmsle_full"] for r in rfe_rec], "full_regular": [r["rmsle_full_regular"] for r in rfe_rec],
              "sub": [r["rmsle_sub"] for r in rfe_rec], "sub_regular": [r["rmsle_sub_regular"] for r in rfe_rec]}
    col = lambda k: np.array([r[k] for r in rec]); arr = lambda k: np.array(nested[k])
    return {"n_selected_on_all_rows": len(chosen), "p_cols": len(names_all),
            "preprocessing": {"leaky": float(col("pre").mean()), "nested": float(arr("full").mean()), "diff": corrected_interval(col("pre") - arr("full")),
                              "leaky_regular": float(col("pre_regular").mean()), "nested_regular": float(arr("full_regular").mean()),
                              "diff_regular": corrected_interval(col("pre_regular") - arr("full_regular"))},
            "selection": {"leaky": float(col("sel").mean()), "nested": float(arr("sub").mean()), "full": float(arr("full").mean()),
                          "diff": corrected_interval(col("sel") - arr("sub")), "leaky_minus_full": corrected_interval(col("sel") - arr("full")),
                          "leaky_regular": float(col("sel_regular").mean()), "nested_regular": float(arr("sub_regular").mean()), "full_regular": float(arr("full_regular").mean()),
                          "diff_regular": corrected_interval(col("sel_regular") - arr("sub_regular")),
                          "leaky_minus_full_regular": corrected_interval(col("sel_regular") - arr("full_regular")),
                          "pct_flattered": float(1 - col("sel").mean() / arr("sub").mean())}}


def negative_control(X_dev, y_dev, folds, n_shuffles=5):
    """Prices shuffled among the development houses: there is then nothing to learn. Each pipeline is compared, fold by
    fold, with the prediction of the training mean. A pipeline whose interval lay entirely below zero would be using
    information that it should not have. (On average both lose a little to the mean, because they fit noise.)"""
    out = {"sd_log_price": float(np.std(y_dev)), "n_shuffles": n_shuffles, "runs": []}
    for k in range(n_shuffles):
        ys = np.random.default_rng(SEED + 1000 + k).permutation(y_dev)
        mean = np.array([rmsle(ys[te], np.full(len(te), ys[tr].mean())) for tr, te in folds])
        a = np.array(cross_validate(pipeline_for(ORIGINAL, ridge_model()), X_dev, ys, folds, drop=False)["rmsle"])
        b = np.array(cross_validate(pipeline_for(ENGINEERED, ridge_model()), X_dev, ys, folds, drop=True)["rmsle"])
        out["runs"].append({"mean_predictor": float(mean.mean()), "original": float(a.mean()), "engineered": float(b.mean()),
                            "original_minus_mean": corrected_interval(a - mean), "engineered_minus_mean": corrected_interval(b - mean)})
    d = [r[k]["diff"] for r in out["runs"] for k in ("original_minus_mean", "engineered_minus_mean")]
    out["mean_original_minus_mean"] = float(np.mean([r["original_minus_mean"]["diff"] for r in out["runs"]]))
    out["mean_engineered_minus_mean"] = float(np.mean([r["engineered_minus_mean"]["diff"] for r in out["runs"]]))
    out["lowest_rmsle"] = float(min(min(r["original"], r["engineered"]) for r in out["runs"]))
    out["n_intervals_below_zero"] = int(sum(r[k]["hi"] < 0 for r in out["runs"] for k in ("original_minus_mean", "engineered_minus_mean")))
    out["n_comparisons"] = len(d)
    return out


def split_comparison(X, y_price, raw):
    """The hold-out set of the original study against the one that a later rebuild drew from the written description."""
    _, hold3 = stratified_split(y_price)
    _, hold5 = permutation_split(len(X))
    a, b = set(hold3.tolist()), set(hold5.tolist()); n, k = len(X), len(hold3)
    common = len(a & b)
    return {"n_hold_a3": len(a), "n_hold_a5": len(b), "common": common, "expected_by_chance": k * len(b) / n,
            "p_at_least_common": float(stats.hypergeom.sf(common - 1, n, k, len(b))), "jaccard": common / len(a | b),
            "giant_in_a3": int((X.iloc[hold3]["GrLivArea"] > OUTLIER_SQFT).sum()), "giant_in_a5": int((X.iloc[hold5]["GrLivArea"] > OUTLIER_SQFT).sum()),
            "id1325_in_a3": bool(1325 in set(raw.iloc[hold3]["Id"])), "id1325_in_a5": bool(1325 in set(raw.iloc[hold5]["Id"])),
            "median_price_a3": float(y_price.iloc[hold3].median()), "median_price_a5": float(y_price.iloc[hold5].median()),
            "n_not_normal_a3": int((X.iloc[hold3]["SaleCondition"] != "Normal").sum()), "n_not_normal_a5": int((X.iloc[hold5]["SaleCondition"] != "Normal").sum())}
