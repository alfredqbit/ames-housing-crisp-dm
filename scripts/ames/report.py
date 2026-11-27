"""Reporting: the headline values, the results summary, the assessment against the success criteria, and the model
card, all derived from the metrics files. Nothing here is typed in by hand except the rounding conventions; where a
sentence states a judgment ("nearly half", "cannot be told from zero"), a condition next to it checks that the numbers
of the run support the wording.
"""
import json
import os
import re

import numpy as np

from .config import ROOT

MINUS = "−"


def f(x, d=4):
    """A number with d decimals and a true minus sign."""
    s = f"{x:.{d}f}"
    return MINUS + s[1:] if s.startswith("-") else s


def i(x):
    return f"{int(round(x)):,}"


def ci(v, d=4, lo="lo", hi="hi"):
    return f"[{f(v[lo], d)}, {f(v[hi], d)}]"


def pct(x, d=0):
    return f"{100 * x:.{d}f}%"


def headline(R):
    """The values that the README and the model card quote, as formatted strings keyed by name."""
    H = {}
    L = {(r["model"], r["stage"][:2]): r for r in R["ladder"]}
    LS = {(r["model"], r["stage"][:2]): r for r in R["ladder_steps"]}
    r0, r5, h0, h5 = L[("ridge", "S0")], L[("ridge", "S5")], L[("hgb", "S0")], L[("hgb", "S5")]
    e, sp = R["eda"], R["split"]
    H.update(n=i(e["n"]), p=str(e["p"]), n_dev=i(sp["n_dev"]), n_hold=str(sp["n_hold"]), price_median=i(e["price_median"]), n_folds=str(sp["n_folds"]))
    # RQ1: the ladder
    H.update(ridge_s0=f(r0["rmsle_mean"]), ridge_s5=f(r5["rmsle_mean"]), ridge_gain=f(r5["diff_vs_S0"]), ridge_gain_ci=ci(r5, lo="ci_lo", hi="ci_hi"),
             ridge_gain_pct=f"{100 * -r5['diff_vs_S0'] / r0['rmsle_mean']:.0f}%",
             ridge_reg_s0=f(r0["rmsle_regular"]), ridge_reg_s5=f(r5["rmsle_regular"]), ridge_reg_gain=f(r5["reg_diff_vs_S0"]), ridge_reg_gain_ci=ci(r5, lo="reg_ci_lo", hi="reg_ci_hi"),
             hgb_s0=f(h0["rmsle_mean"]), hgb_s5=f(h5["rmsle_mean"]), hgb_gain=f(h5["diff_vs_S0"]), hgb_gain_ci=ci(h5, lo="ci_lo", hi="ci_hi"),
             hgb_reg_s0=f(h0["rmsle_regular"]), hgb_reg_s5=f(h5["rmsle_regular"]))
    m = LS[("ridge", "S5")]["mae_regular"]["vs_S0"]
    H.update(ridge_reg_mae_gain="$" + i(abs(m["diff"])), ridge_reg_mae_gain_ci=f"[{i(abs(m['hi']))}, {i(abs(m['lo']))}]")
    A = R["attribution"]; ar = A["ridge"]["rmsle_regular"]
    for step in ("rule", "logscale", "creation", "ordinal", "imputation"):
        v = ar["steps"][step]["shapley"]
        H[f"shapley_{step}"] = f(v["diff"]); H[f"shapley_{step}_ci"] = ci(v); H[f"shapley_{step}_share"] = pct(ar["steps"][step]["share_of_total"])
    H.update(creation_first=f(ar["steps"]["creation"]["first"]["diff"]), creation_last=f(ar["steps"]["creation"]["last"]["diff"]),
             rule_alone=f(ar["rule_alone"]["mean"]), others_after_rule=f(ar["others_after_rule"]["diff"]), others_after_rule_ci=ci(ar["others_after_rule"]),
             n_subsets=str(A["n_subsets"]), n_orders=str(A["n_orders"]))
    B = R["boosting_settings"]; g = B["grid"]
    fx, bst, bl = g[B["paper_index"]]["minus_ridge_regular"], g[B["best_index"]]["minus_ridge_regular"], B["best_ladder_change"]["diff_regular"]
    H.update(boost_vs_ridge_fixed=f(fx["diff"]), boost_vs_ridge_fixed_ci=ci(fx), boost_vs_ridge_best=f(bst["diff"]), boost_vs_ridge_best_ci=ci(bst),
             boost_best_ladder=f(bl["diff"]), boost_best_ladder_ci=ci(bl), boost_n_settings=str(B["n_settings"]))
    # hold-out
    Ho = R["holdout"]; hd = R["holdout_diffs"]["ridge_eng_minus_orig"]
    H.update(hold_ridge_orig=f(Ho["ridge | original"]["rmsle"]), hold_ridge_eng=f(Ho["ridge | engineered"]["rmsle"]), hold_diff=f(hd["diff"]), hold_diff_ci=ci(hd),
             hold_hgb_orig=f(Ho["hgb | original"]["rmsle"]), hold_hgb_eng=f(Ho["hgb | engineered"]["rmsle"]),
             hold_hgb_diff=f(R["holdout_diffs"]["hgb_eng_minus_orig"]["diff"]), hold_hgb_diff_ci=ci(R["holdout_diffs"]["hgb_eng_minus_orig"]),
             hold_ridge_eng_mae="$" + i(Ho["ridge | engineered"]["mae_usd"]), hold_ridge_eng_within10=pct(Ho["ridge | engineered"]["within_10pct"], 1))
    # related features
    c, im = R["collinearity"], R["importance"]
    single = max(v["mean"] for v in im["single"].values())
    H.update(eng_cols=str(c["p"]), ridge_df=f"{c['df_ridge']:.0f}", near_dup=str(c["n_near_duplicates"]), coef_with=f"{im['with_relatives']['coef_GrLivArea']:.3f}",
             coef_without=f"{im['without_relatives']['coef_GrLivArea']:.3f}", perm_single=f"{single:.3f}", perm_joint=f"{im['joint']['mean']:.3f}", perm_ratio=f"{im['joint_over_sum']:.1f}")
    # RQ2: selection
    rc, rh, lk, nc = R["rfe_cv"], R["rfe_holdout"], R["leak_controls"], R["negative_control"]
    H.update(rfe_k_median=f"{rc['k_median']:g}", rfe_k_min=str(rc["k_min"]), rfe_k_max=str(rc["k_max"]), rfe_p=f"{np.median(rc['p_cols']):.0f}",
             rfe_sub=f(rc["rmsle_sub"]), rfe_full=f(rc["rmsle_full"]), rfe_diff=f(rc["diff"]["diff"]), rfe_diff_ci=ci(rc["diff"]), rfe_jaccard=pct(rc["stability"]["jaccard_mean"]),
             rfe_hold_k=str(rh["k_1se"]), rfe_hold_sub=f(rh["sub"]["rmsle"]), rfe_hold_full=f(rh["full"]["rmsle"]), rfe_hold_diff=f(rh["diff"]["diff"]), rfe_hold_diff_ci=ci(rh["diff"]),
             leak_sel=f(lk["selection"]["leaky"]), leak_sel_diff=f(-lk["selection"]["diff"]["diff"]),
             leak_sel_ci=f"[{f(-lk['selection']['diff']['hi'])}, {f(-lk['selection']['diff']['lo'])}]", leak_sel_pct=pct(lk["selection"]["pct_flattered"]),
             leak_pre=f(lk["preprocessing"]["diff"]["diff"]), leak_pre_ci=ci(lk["preprocessing"]["diff"]),
             neg_below_zero=str(nc["n_intervals_below_zero"]), neg_comparisons=str(nc["n_comparisons"]))
    # RQ3: replicability, reproducibility, generalizability
    if "a3_rerun" in R:
        a1, a2 = R["a3_rerun"]["one_thread"], R["a3_rerun"]["two_threads"]
        H.update(rerun_cfg=str(a1["n_configs"]), rerun_cfg_changed=str(a1["n_configs"] - a1["n_configs_rmsle_identical"]),
                 rerun_max_diff=f"{np.ceil(a1['max_abs_rmsle_diff'] * 1e4) / 1e4:.4f}", rerun_two_threads_identical=str(a2["n_configs_rmsle_identical"]))
    sc, P = R["split_comparison"], R["partitions"]; D, S, gi = P["differences"], P["scoped"], P["giant"]
    H.update(split_common=str(sc["common"]), part_n=str(P["n"]), part_ridge_neg=str(D["ridge_eng_minus_orig"]["n_below_zero"]), part_hgb_neg=str(D["hgb_eng_minus_orig"]["n_below_zero"]),
             part_ridge_rule_neg=str(S["all"]["ridge_eng_minus_origrule"]["n_below_zero"]), part_rfe_worse=str(P["n"] - D["rfe_minus_full"]["n_below_zero"]),
             part_rfe_mean=f"{D['rfe_minus_full']['mean']:.3f}", part_hgb_beats=str(D["hgb_minus_ridge_eng"]["n_below_zero"]), part_with_giant=str(gi["n_with"]),
             part_no_giant=str(gi["n_without"]), part_level_no_giant=f(gi["ridge_eng_without"]), part_level_giant=f(gi["ridge_eng_with"]),
             part_ridge_max=f"{-min(D['ridge_eng_minus_orig']['values']):.3f}")
    pw, seg, T, G = R["power"], R["segments"], R["temporal"], R["grouped"]
    H.update(power_ridge=f"{pw['ridge_eng_vs_orig']['regular']['power_at_n_hold']:.2f}", power_hgb=f"{pw['hgb_eng_vs_orig']['regular']['power_at_n_hold']:.2f}",
             giant_share=pct(seg["share_houses_giant"], 1), giant_sq_share=pct(seg["share_sq_error_giant"]["ridge_eng"]))
    for model, name in (("ridge", "ridge"), ("hgb", "hgb")):
        bt, rf = T["by_time"][model + "_eng"], T["reference"][model + "_eng"]["regular"]
        H[f"time_{name}"] = f(bt["rmsle"]); H[f"time_{name}_ref"] = f(rf["mean"]); H[f"time_{name}_pct"] = f"{100 * (rf['ratio_time_to_mean'] - 1):.0f}%"
        H[f"time_{name}_above"] = str(rf["n_at_or_above_time"]); H[f"nbhd_{name}_pct"] = f"{100 * (G[model + '_eng']['regular']['ratio_of_means'] - 1):.0f}%"
        H[f"seg_ratio_{name}"] = f"{seg['ratio_other_to_normal_regular'][model + '_eng']:.1f}"
    H.update(time_n_ref=str(T["n_ref"]), time_bias=f"{100 * np.expm1(T['by_time']['ridge_eng']['bias_log']):.1f}%",
             seg_normal=f(seg["ridge_eng"]["normal_sale_regular"]["rmsle"]), seg_other=f(seg["ridge_eng"]["other_sale_regular"]["rmsle"]),
             seg_other_share=pct(seg["share_houses_other_sale_regular"]), seg_other_sq_share=pct(seg["share_sq_error_other_sale_regular"]["ridge_eng"]))
    rebuild = os.path.join(ROOT, "scripts", "legacy", "a5_rebuild_record.json")
    if os.path.exists(rebuild):
        with open(rebuild, encoding="utf-8") as fh:
            A5 = json.load(fh)
        H.update(rebuild_rmsle=f(A5["holdout_full_model"]["rmsle"]), rebuild_feat_diff=str(A5["n_created_defined_differently"]), rebuild_n_created=str(A5["n_created_features"]))
    return H


_NUMBER = re.compile("[-\u2212]?\\d[\\d,]*(?:\\.\\d+)?")


def agreement(a, b):
    """Compare two printed values: "same", "last digit" (every number within one unit of its last printed digit, and
    the text around the numbers equal), or "different"."""
    if a == b:
        return "same"
    if b is None or _NUMBER.sub("#", a) != _NUMBER.sub("#", b):
        return "different"

    def numbers(s):
        out = []
        for m in _NUMBER.finditer(s):
            t = m.group(0).replace(MINUS, "-").replace(",", "")
            out.append((float(t), len(t.split(".")[1]) if "." in t else 0))
        return out

    close = all(da == db and abs(x - y) <= 10.0 ** -da * 1.000001 for (x, da), (y, db) in zip(numbers(a), numbers(b)))
    return "last digit" if close else "different"


def _raw(R):
    """Unformatted values behind the judgments of criteria()."""
    L = {(r["model"], r["stage"][:2]): r for r in R["ladder"]}
    return L[("ridge", "S5")], L[("hgb", "S5")]


def criteria(R):
    """The success criteria of phase 1, each with the evidence of this run and a verdict. A verdict is printed only
    when the numbers of the run satisfy the condition that its wording needs; otherwise the row says so."""
    H = headline(R); r5, h5 = _raw(R)
    rc, lk, nc, P, A = R["rfe_cv"], R["leak_controls"], R["negative_control"], R["partitions"], R["attribution"]
    D = P["differences"]; n = P["n"]
    unsupported = "the wording of the full run does not apply to this run; read the evidence"
    rows = []

    def add(cid, evidence, verdict, condition):
        rows.append({"id": cid, "evidence": evidence, "verdict": verdict if condition else unsupported})

    add("C1", f"Ridge regression, S5 against S0: {H['ridge_gain']} {H['ridge_gain_ci']}. Gradient boosting: {H['hgb_gain']} {H['hgb_gain_ci']}.",
        "Met for ridge regression (the interval excludes zero); not met for gradient boosting at its fixed settings (the interval includes zero).",
        r5["ci_hi"] < 0 and h5["ci_lo"] < 0 < h5["ci_hi"])
    add("C2", f"All {H['n_subsets']} combinations scored; over the {H['n_orders']} orders the outlier rule received {H['shapley_rule']} {H['shapley_rule_ci']}, "
              f"{H['shapley_rule_share']} of the gain; feature creation {H['creation_first']} when added first and {H['creation_last']} when added last.",
        "Done. Credit depends on the order; the largest share goes to the rule that removes four houses from the training rows.",
        A["n_subsets"] == 32 and A["n_orders"] == 120 and max(A["steps"], key=lambda s: A["ridge"]["rmsle_regular"]["steps"][s]["share_of_total"]) == "rule")
    worse = n - D["rfe_minus_full"]["n_below_zero"]
    add("C3", f"Subset minus full model in cross-validation: {H['rfe_diff']} {H['rfe_diff_ci']} with a median of {H['rfe_k_median']} of about {H['rfe_p']} columns; "
              f"worse than the full model in {worse} of {n} new partitions (mean {H['part_rfe_mean']}).",
        "Not met. One cross-validation cannot tell the subset from the full model, but over repeated partitions it costs a small, consistent amount: a smaller model, not a better one.",
        rc["diff"]["lo"] < 0 < rc["diff"]["hi"] and worse > 0.75 * n)
    if "a3_rerun" in R:
        a1, a2 = R["a3_rerun"]["one_thread"], R["a3_rerun"]["two_threads"]
        add("C4", f"Rerun on one thread: {H['rerun_cfg_changed']} of {H['rerun_cfg']} configurations changed, by at most {H['rerun_max_diff']}. "
                  f"Rerun on the original two threads: {H['rerun_two_threads_identical']} of {H['rerun_cfg']} identical.",
            "Met once the thread count of the original run was restored; with another thread count, digits changed and no conclusion did.",
            a2["n_configs_rmsle_identical"] == a2["n_configs"] and a1["max_abs_rmsle_diff"] < 5e-4)
    add("C5", f"Engineered features lowered the hold-out error of ridge regression in {H['part_ridge_neg']} of {n} partitions and of gradient boosting in {H['part_hgb_neg']}.",
        "Met for ridge regression (the direction holds almost always); weak for gradient boosting. The size of the gain varies widely between partitions.",
        D["ridge_eng_minus_orig"]["n_below_zero"] >= 0.9 * n and D["hgb_eng_minus_orig"]["n_below_zero"] < 0.75 * n)
    add("C6", f"Ridge regression, houses at or below 4,000 sq ft: later years {H['time_ridge']} against {H['time_ridge_ref']} on random splits (+{H['time_ridge_pct']}); "
              f"unseen neighborhoods +{H['nbhd_ridge_pct']}; sales that are not normal {H['seg_other']} against {H['seg_normal']} ({H['seg_ratio_ridge']} times).",
        "Reported. A random split overstates the accuracy to expect on next year's sales, on new neighborhoods, and on unusual sales.",
        float(H["seg_ratio_ridge"]) > 1.2 and R["temporal"]["reference"]["ridge_eng"]["regular"]["ratio_time_to_mean"] > 1.05)
    add("C7", f"Selection made once before the folds: {H['leak_sel']} instead of {H['rfe_sub']} (lower by {H['leak_sel_diff']} {H['leak_sel_ci']}). Preprocessing fitted once: "
              f"{H['leak_pre']} {H['leak_pre_ci']}. Shuffled prices: {H['neg_below_zero']} of {H['neg_comparisons']} intervals below the mean predictor.",
        "Met. The design detects a selection leak, which would have flattered the subset; a preprocessing leak is negligible here; no pipeline predicts shuffled prices.",
        lk["selection"]["diff"]["hi"] < 0 and lk["preprocessing"]["diff"]["lo"] < 0 < lk["preprocessing"]["diff"]["hi"] and nc["n_intervals_below_zero"] == 0)
    rows.append({"id": "C8", "evidence": "python scripts/run_all.py reruns every number; python scripts/check_reproducibility.py compares the rerun with outputs/reference/ value by value.",
                 "verdict": "Checked by the script after every run (see the README for the result on the reference environment)."})
    return rows


def summary_markdown(R):
    """The results table of the README: one row per finding, every number taken from results.json."""
    H = headline(R)
    rows = [
        ("RQ1", "Ridge regression, whole ladder (S0 to S5), all test houses", f"RMSLE {H['ridge_s0']} to {H['ridge_s5']}: {H['ridge_gain']} {H['ridge_gain_ci']}, about {H['ridge_gain_pct']} of the error"),
        ("RQ1", "Ridge regression, test houses at or below 4,000 sq ft", f"RMSLE {H['ridge_reg_s0']} to {H['ridge_reg_s5']}: {H['ridge_reg_gain']} {H['ridge_reg_gain_ci']}; mean absolute error lower by {H['ridge_reg_mae_gain']} {H['ridge_reg_mae_gain_ci']} per house"),
        ("RQ1", "Gradient boosting, whole ladder, all test houses", f"RMSLE {H['hgb_s0']} to {H['hgb_s5']}: {H['hgb_gain']} {H['hgb_gain_ci']} (not distinguishable from zero)"),
        ("RQ1", f"Credit over all {H['n_orders']} orders of the five steps (ridge, houses at or below 4,000 sq ft)", f"outlier rule {H['shapley_rule']} {H['shapley_rule_ci']}, {H['shapley_rule_share']} of the gain; log and scaling {H['shapley_logscale']} {H['shapley_logscale_ci']}; feature creation {H['shapley_creation']} {H['shapley_creation_ci']} ({H['creation_first']} when added first, {H['creation_last']} when added last)"),
        ("RQ1", f"Hold-out set ({H['n_hold']} houses), ridge regression", f"RMSLE {H['hold_ridge_orig']} original, {H['hold_ridge_eng']} engineered: {H['hold_diff']} {H['hold_diff_ci']} (one hold-out set cannot show the gain)"),
        ("RQ1", f"Hold-out set ({H['n_hold']} houses), gradient boosting", f"RMSLE {H['hold_hgb_orig']} original, {H['hold_hgb_eng']} engineered: {H['hold_hgb_diff']} {H['hold_hgb_diff_ci']}"
                + (" (the interval ends at zero after rounding)" if abs(round(R["holdout_diffs"]["hgb_eng_minus_orig"]["hi"], 4)) == 0 else "")
                + f"; over {H['part_n']} new partitions the difference is negative in {H['part_hgb_neg']}"),
        ("RQ1", "Boosting minus ridge on the engineered features (houses at or below 4,000 sq ft)", f"{H['boost_vs_ridge_fixed']} {H['boost_vs_ridge_fixed_ci']} at the fixed settings; {H['boost_vs_ridge_best']} {H['boost_vs_ridge_best_ci']} at the best of {H['boost_n_settings']} settings"),
        ("RQ2", "Recursive feature elimination nested in the folds", f"keeps a median of {H['rfe_k_median']} columns ({H['rfe_k_min']} to {H['rfe_k_max']}) of about {H['rfe_p']}; RMSLE {H['rfe_sub']} against {H['rfe_full']}: {H['rfe_diff']} {H['rfe_diff_ci']}; two folds share {H['rfe_jaccard']} of their selected columns"),
        ("RQ2", "Leak control: selection made once on all development rows", f"would have reported {H['leak_sel']}, lower by {H['leak_sel_diff']} {H['leak_sel_ci']} and seemingly better than the full model"),
        ("RQ2", "Leak control: preprocessing fitted once on all development rows", f"changes the error by {H['leak_pre']} {H['leak_pre_ci']}"),
        ("RQ3", "Replicability: archived code of the original study rerun without change", f"{H.get('rerun_cfg_changed', '?')} of {H.get('rerun_cfg', '?')} configurations changed, by at most {H.get('rerun_max_diff', '?')}, with one thread; all {H.get('rerun_two_threads_identical', '?')} identical with the original two threads"),
        ("RQ3", f"Reproducibility: {H['part_n']} new partitions", f"engineered features lower the hold-out RMSLE of ridge in {H['part_ridge_neg']} and of boosting in {H['part_hgb_neg']}; the selected subset is worse than the full model in {H['part_rfe_worse']}; boosting beats ridge in {H['part_hgb_beats']}"),
        ("RQ3", "Why cross-validation and the hold-out set disagree", f"hold-out RMSLE of the engineered ridge model averages {H['part_level_no_giant']} in the {H['part_no_giant']} partitions without a house above 4,000 sq ft in the hold-out set and {H['part_level_giant']} in the {H['part_with_giant']} with one"),
        ("RQ3", "Power of one hold-out set of 292 houses", f"detects the ridge gain with probability {H['power_ridge']} and the boosting gain with probability {H['power_hgb']}"),
        ("RQ3", "Generalizability: later years (train 2006 to 2008, test 2009 and 2010)", f"ridge RMSLE {H['time_ridge']}, {H['time_ridge_pct']} above the mean of {H['time_n_ref']} random splits of the same sizes ({H['time_ridge_above']} of them as high); boosting {H['time_hgb_pct']} above"),
        ("RQ3", "Generalizability: neighborhoods absent from training", f"error {H['nbhd_ridge_pct']} higher than on random folds for ridge, {H['nbhd_hgb_pct']} for boosting"),
        ("RQ3", "Generalizability: kind of sale", f"ridge RMSLE {H['seg_normal']} on normal sales and {H['seg_other']} on the others ({H['seg_ratio_ridge']} times), which are {H['seg_other_share']} of the houses and {H['seg_other_sq_share']} of the squared error"),
        ("Diagnostics", "Related features", f"{H['eng_cols']} columns act as {H['ridge_df']} effective parameters; {H['near_dup']} pairs correlate at .99 or more; the coefficient of living area is {H['coef_with']} with its related columns and {H['coef_without']} without three of them; shuffling the seven floor-area columns together raises the error {H['perm_ratio']} times as much as the sum of shuffling each alone"),
    ]
    out = ["| Question | Analysis | Result |", "|---|---|---|"] + [f"| {a} | {b} | {c} |" for a, b, c in rows]
    return "\n".join(out) + "\n"


def model_card(meta, D):
    """The model card as Markdown, from the metadata of the model, the metrics of phase 6, and the merged results."""
    from .pipeline import merge_results
    R, _ = merge_results(); H = headline(R)
    cov = {r["group"]: r for r in D["band_coverage"]}; b = meta["error_bands"]

    def level(row, lv="90"):
        """Coverage of a band on the hold-out set against its nominal level, judged by two binomial standard errors."""
        n, nominal = row["holdout_houses"], int(lv) / 100
        se = (nominal * (1 - nominal) / n) ** 0.5
        return "below its nominal level" if row[f"covered_{lv}"] < nominal - 2 * se else "above its nominal level" if row[f"covered_{lv}"] > nominal + 2 * se else "in line with its nominal level"

    def band(group, lv):
        lo, hi = (100 * np.expm1(v) for v in b[group][lv])
        return f"{f(lo, 1)}% to +{hi:.1f}%"

    lines = [
        "# Model card: ridge regression on engineered features, Ames house prices", "",
        "Generated by `scripts/06_deployment.py` from the files in `outputs/metrics/`. Do not edit by hand.", "",
        "## The model", "",
        f"- **Predicts** the sale price of a house; the model itself predicts {meta['target']}.",
        f"- **Form**: ridge regression on {meta['n_model_columns']} columns produced by the feature ladder (rung S5: domain imputation, ordinal coding, 20 created features, "
        f"log transform, scaling, one-hot encoding). The penalty, {meta['alpha']:.3g}, was chosen by leave-one-out cross-validation among 30 values.",
        f"- **Fitted on** {meta['n_training_rows']:,} houses: the development set without the four houses above 4,000 sq ft. The hold-out set was never used for fitting.",
        "- **Files**: `outputs/models/ames_ridge_engineered.joblib` (preparation and regression in one scikit-learn pipeline) and `outputs/models/model_metadata.json`.",
        f"- **Software**: Python {meta['software']['python']}, scikit-learn {meta['software']['scikit_learn']}; seed {meta['seed']}.", "",
        "## Intended use", "",
        "Estimating the sale price of residential property in Ames, Iowa, from the 79 characteristics in the assessor's records, for teaching and for research on how "
        "predictive models are evaluated.", "",
        "Not intended for decisions about a single property (lending, taxation, listing), for other housing markets, or for sales after 2010 without refitting: "
        "the model was never tested for those uses.", "",
        "## Evaluation", "",
        "RMSLE is the root mean squared error of log price; about 0.11 means a typical error near 11% of the price.", "",
        "| Test | Result |", "|---|---|",
        f"| Repeated cross-validation ({H['n_folds']} folds), all test houses | RMSLE {H['ridge_s5']} |",
        f"| Repeated cross-validation, test houses at or below 4,000 sq ft | RMSLE {H['ridge_reg_s5']} |",
        f"| Hold-out set ({H['n_hold']} houses, none above 4,000 sq ft) | RMSLE {H['hold_ridge_eng']}; mean absolute error {H['hold_ridge_eng_mae']}; {H['hold_ridge_eng_within10']} of predictions within 10% of the price |",
        f"| {H['part_n']} new partitions of the data | hold-out RMSLE averages {H['part_level_no_giant']} without a house above 4,000 sq ft in the hold-out set and {H['part_level_giant']} with one |",
        f"| Later years (fitted on 2006 to 2008, tested on 2009 and 2010) | RMSLE {H['time_ridge']}, {H['time_ridge_pct']} above random splits of the same sizes; predictions ran {H['time_bias']} high on average |",
        f"| Neighborhoods absent from training | error {H['nbhd_ridge_pct']} higher than on random folds |",
        f"| Kind of sale | RMSLE {H['seg_normal']} on normal sales, {H['seg_other']} on other sales ({H['seg_ratio_ridge']} times) |", "",
        "## Error band of one prediction", "",
        f"`scripts/predict.py` reports a band around each predicted price. It is empirical: the percentiles of the cross-validated errors of the {b['normal']['n'] + b['other']['n']:,} development "
        "houses at or below 4,000 sq ft, taken separately for normal sales and for other sales because their errors differ.", "",
        "| Kind of sale | Development houses | 80% band around the prediction | 90% band | Hold-out houses | Prices inside the 80% band | Prices inside the 90% band |", "|---|---|---|---|---|---|---|",
        f"| Normal | {b['normal']['n']:,} | {band('normal', '80')} | {band('normal', '90')} | {cov['normal sales']['holdout_houses']} | {pct(cov['normal sales']['covered_80'], 1)} | {pct(cov['normal sales']['covered_90'], 1)} |",
        f"| Other | {b['other']['n']:,} | {band('other', '80')} | {band('other', '90')} | {cov['other sales']['holdout_houses']} | {pct(cov['other sales']['covered_80'], 1)} | {pct(cov['other sales']['covered_90'], 1)} |",
        f"| All | {b['normal']['n'] + b['other']['n']:,} | | | {cov['all sales']['holdout_houses']} | {pct(cov['all sales']['covered_80'], 1)} | {pct(cov['all sales']['covered_90'], 1)} |", "",
        f"On the hold-out set the 90% band contained {pct(cov['normal sales']['covered_90'], 1)} of the {cov['normal sales']['holdout_houses']} normal sales ({level(cov['normal sales'])}) and "
        f"{pct(cov['other sales']['covered_90'], 1)} of the {cov['other sales']['holdout_houses']} other sales ({level(cov['other sales'])}); a share counts as in line when it is within two binomial "
        "standard errors of 90%. Where the share is below the nominal level the band is too narrow, and the prediction is a rough guide. Sales that are not normal "
        "(mostly unfinished new homes, foreclosures and other abnormal sales, and sales within a family) are a mixed group.", "",
        "The band assumes that a new house resembles the development houses. It says nothing reliable about the cases that the flags below mark.", "",
        "## Input checks", "",
        "Before scoring, `predict.py` stops if a required column is missing or a numeric column is not numeric, and flags each house that lies outside what was evaluated:", "",
    ]
    from .deployment import FLAGS
    lines += [f"- `{k}`: {v}" for k, v in FLAGS.items()]
    lines += ["",
        f"On the hold-out set, {D['n_holdout_flagged']} of {D['holdout']['n']} houses carry at least one flag "
        f"({', '.join(f'{k}: {v}' for k, v in D['holdout_flags'].items() if v)}).", "",
        "## Limits", "",
        "- One city and five years of sales. Prices are not adjusted for time, and the median price fell over the period, so predictions for later sales run high.",
        f"- A coefficient is a share among related columns, not the effect of a feature: {H['eng_cols']} columns act as {H['ridge_df']} effective parameters, and the coefficient of living area "
        f"changes from {H['coef_with']} to {H['coef_without']} when three related columns are removed, at the same error.",
        "- Houses above 4,000 sq ft were excluded from fitting. A linear model extrapolates for them and can be far off.",
        "- The evaluation resamples the same 1,460 houses. It shows sensitivity to the split, not performance on an independent sample.", "",
        "## Monitoring and maintenance", "",
        "1. Log every scored house with its flags; review flagged houses by hand.",
        "2. When sale prices of scored houses become known, recompute RMSLE by year of sale, by kind of sale, and by neighborhood, and compare them with the table above "
        "and with the share of prices inside the bands.",
        "3. Refit when the error on recent sales exceeds the later-years value above or when coverage of the 90% band falls clearly below 90%. Refitting means adding the new "
        "sales to `data/raw/`, rerunning `python scripts/run_all.py`, and reading the evaluation again before the new model replaces the old one.",
        "4. A joblib file runs code when loaded. Load only a model file that you built yourself (`python scripts/06_deployment.py`) or whose source you trust, with the "
        "package versions in `requirements.txt`.", ""]
    return "\n".join(lines)
