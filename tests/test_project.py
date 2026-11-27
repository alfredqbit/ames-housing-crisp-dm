"""Tests of the data, the split, the leak safety of the preparation, the statistics, and the deployed model.

    python -m pytest tests            (about 20 seconds)
    python tests/test_project.py      the same without pytest

The tests refit two ridge models and nothing else, so they are quick. They read the reference values in
outputs/reference/ and, where present, the outputs of a complete run.
"""
import itertools
import json
import os
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np                                                    # noqa: E402
import pandas as pd                                                   # noqa: E402
from threadpoolctl import threadpool_limits                           # noqa: E402

from ames import business, data, deployment, metrics, modeling, pipeline, report   # noqa: E402
from ames.config import OUTLIER_SQFT, SEED                            # noqa: E402
from ames.preparation import CREATED_DEFINITIONS, ENGINEERED, ORIGINAL, STAGE_ADDS, STAGES, FeatureCreator, make_prep, ridge_model   # noqa: E402

with open(os.path.join(ROOT, "outputs", "reference", "results.json"), encoding="utf-8") as _f:
    REFERENCE = json.load(_f)
_CTX = {}


def ctx():
    if not _CTX:
        _CTX["c"] = pipeline.load_context()                            # raises if the SHA-256 hash of train.csv is not the expected one
    return _CTX["c"]


def test_data_file_and_split():
    c = ctx()
    assert c.X.shape == (1460, 79) and len(c.idx_dev) == 1168 and len(c.idx_hold) == 292
    assert not set(c.idx_dev) & set(c.idx_hold) and len(c.folds) in (5, 10)
    assert int((c.X_hold["GrLivArea"] > OUTLIER_SQFT).sum()) == 0      # the first partition has no very large house in its hold-out set
    assert REFERENCE["split"]["n_dev"] == 1168 and REFERENCE["split"]["giant_in_dev"] == int((c.X_dev["GrLivArea"] > OUTLIER_SQFT).sum())
    again_dev, again_hold = data.stratified_split(c.y_price)           # the split is a function of the data and the seed
    assert np.array_equal(again_dev, c.idx_dev) and np.array_equal(again_hold, c.idx_hold)


def test_holdout_error_matches_reference():
    c = ctx()
    with threadpool_limits(limits=1):
        for label, kw, drop in (("original", ORIGINAL, False), ("engineered", ENGINEERED, True)):
            p = modeling.fit_predict(kw, ridge_model(), c.X_dev, c.y_dev, c.X_hold, drop)
            want = REFERENCE["holdout"][f"ridge | {label}"]["rmsle"]
            assert abs(metrics.rmsle(c.y_hold, p) - want) < 5e-4, (label, metrics.rmsle(c.y_hold, p), want)


def test_preparation_learns_from_training_rows_only():
    """Changing the evaluation rows must not change anything that the preparation learned or the training matrix."""
    c = ctx(); tr, te = c.folds[0]
    X_tr, X_te = c.X_dev.iloc[tr], c.X_dev.iloc[te].copy()
    prep = make_prep(**ENGINEERED).fit(X_tr, c.y_dev[tr])
    before = prep.transform(X_te)
    X_other = X_te.copy(); X_other["GrLivArea"] = X_other["GrLivArea"] * 3; X_other["LotFrontage"] = np.nan; X_other["Neighborhood"] = "Elsewhere"
    prep.transform(X_other)                                            # transforming other rows changes no fitted value
    assert prep.transform(X_te).equals(before)
    one_by_one = pd.concat([prep.transform(X_te.iloc[[j]]) for j in range(5)])
    assert np.allclose(one_by_one.to_numpy(float), before.iloc[:5].to_numpy(float))    # a row's features do not depend on the other test rows
    assert "Elsewhere" not in " ".join(before.columns)                 # a category unseen in training gets no column


def test_outlier_rule_touches_training_rows_only():
    c = ctx()
    r = metrics.cross_validate(modeling.pipeline_for(ENGINEERED, ridge_model()), c.X_dev, c.y_dev, c.folds[:1], drop=True)
    assert len(r["pred"][0]) == len(c.folds[0][1])                     # every test house is predicted, also those above 4,000 sq ft
    assert len(data.regular_rows(c.X_dev, c.folds[0][0])) <= len(c.folds[0][0])


def test_feature_documentation_matches_code():
    assert list(CREATED_DEFINITIONS) and set(CREATED_DEFINITIONS) == set(FeatureCreator.CREATED) and len(FeatureCreator.CREATED) == 20
    assert set(STAGE_ADDS) == set(STAGES)
    X = FeatureCreator().fit_transform(make_prep(**ENGINEERED).named_steps["clean"].fit(ctx().X_dev).transform(ctx().X_dev))
    assert np.array_equal(X["TotalSF"], X["TotalBsmtSF"] + X["1stFlrSF"] + X["2ndFlrSF"])
    assert np.array_equal(X["HouseAge"], (X["YrSold"] - X["YearBuilt"]).clip(lower=0)) and np.array_equal(X["QualxSF"], X["OverallQual"] * X["TotalSF"])


def test_corrected_interval_formula():
    d = np.array([0.01, -0.02, 0.005, 0.0, -0.01, 0.02, -0.015, 0.01, 0.0, -0.005])
    got = metrics.corrected_interval(d, n_splits=5)
    se = np.sqrt((1 / 10 + 1 / 4) * d.var(ddof=1))                     # Nadeau and Bengio (2003): 1/J + n_test/n_train
    assert abs(got["diff"] - d.mean()) < 1e-15 and abs(got["se"] - se) < 1e-15 and got["lo"] < got["diff"] < got["hi"]
    plain = np.sqrt(d.var(ddof=1) / 10)
    assert abs(se / plain - np.sqrt(3.5)) < 1e-12                      # the corrected interval is about 1.9 times as wide as the plain one


def test_shapley_values_sum_to_the_total_change():
    rng = np.random.default_rng(SEED); steps = modeling.STEPS
    values = {frozenset(S): rng.normal(size=4) for r in range(len(steps) + 1) for S in itertools.combinations(steps, r)}
    phi = modeling.shapley(values)
    total = values[frozenset(steps)] - values[frozenset()]
    assert np.allclose(sum(phi.values()), total)
    additive = {S: np.array([sum(len(s) for s in S)], float) for S in values}       # a game in which each step adds its own amount
    assert all(abs(float(v[0]) - len(k)) < 1e-12 for k, v in modeling.shapley(additive).items())


def test_brief_and_criteria_are_consistent():
    B = business.brief()
    ids = [c["id"] for c in B["success_criteria"]]
    assert ids == [f"C{j}" for j in range(1, len(ids) + 1)] and set(B["research_questions"]) == {"RQ1", "RQ2", "RQ3"}
    assessed = [r["id"] for r in report.criteria(REFERENCE)]
    assert assessed == ids                                             # every criterion of phase 1 is assessed in phase 5
    assert not any("does not apply" in r["verdict"] for r in report.criteria(REFERENCE))


def test_input_checks_of_the_deployed_model():
    c = ctx(); keep = data.regular_rows(c.X_dev, np.arange(len(c.X_dev)))
    scope = deployment.training_scope(c.X_dev.iloc[keep])
    houses = c.raw.iloc[c.idx_hold[:4]].drop(columns=["SalePrice"]).reset_index(drop=True)
    houses.loc[0, "GrLivArea"] = 5000; houses.loc[1, "Neighborhood"] = "Elsewhere"; houses.loc[2, "YrSold"] = 2015; houses.loc[3, "SaleCondition"] = "Abnorml"
    X, flags, notes = deployment.validate(houses, scope)
    assert list(X.columns) == list(c.X.columns)
    assert flags.loc[0, "above_4000_sqft"] and flags.loc[1, "unseen_category"] and flags.loc[2, "outside_2006_2010"] and flags.loc[3, "sale_not_normal"]
    assert "Neighborhood" in notes[1]
    try:
        deployment.validate(houses.drop(columns=["OverallQual"]), scope)
    except ValueError as e:
        assert "OverallQual" in str(e)
    else:
        raise AssertionError("a missing column must stop the scoring")


def test_saved_model_reproduces_the_holdout_error():
    if not os.path.exists(deployment.MODEL_FILE):
        return                                                         # phase 6 has not run on this machine
    model, meta = deployment.load()
    c = ctx(); houses = c.raw.iloc[c.idx_hold].drop(columns=["SalePrice"]).reset_index(drop=True)
    with threadpool_limits(limits=1):
        pred, p_log, _ = deployment.predict_frame(model, houses, meta)
    assert abs(metrics.rmsle(c.y_hold, p_log) - REFERENCE["holdout"]["ridge | engineered"]["rmsle"]) < 5e-4
    assert (pred["lower_90"] < pred["predicted_price"]).all() and (pred["predicted_price"] < pred["upper_90"]).all()
    assert (pred["lower_90"] <= pred["lower_80"]).all() and (pred["upper_80"] <= pred["upper_90"]).all()


def test_outputs_follow_from_the_metrics_files():
    merged, missing = pipeline.merge_results()
    path = pipeline.metrics_path("results")
    if missing or not os.path.exists(path):
        return                                                         # no complete run on this machine
    with open(path, encoding="utf-8") as f:
        assert json.load(f) == merged                                  # results.json is the phase files, merged
    summary = os.path.join(ROOT, "outputs", "tables", "results_summary.md")
    readme = os.path.join(ROOT, "README.md")
    if os.path.exists(summary) and os.path.exists(readme) and not pipeline.FAST:
        with open(summary, encoding="utf-8") as f:
            table = f.read()
        assert table == report.summary_markdown(merged)
        with open(readme, encoding="utf-8") as f:
            assert table.strip() in f.read()                           # the results table of the README is the generated one


def test_statements_of_the_readme_are_supported():
    """The README describes the data and summarizes the findings in words; the reference values must support each phrase."""
    R = REFERENCE; e = R["eda"]
    assert (e["n"], e["p"], e["n_numeric"], e["n_categorical"], e["n_cols_with_na"]) == (1460, 79, 36, 43, 19) and round(e["price_median"]) == 163000
    assert (R["split"]["n_dev"], R["split"]["n_hold"], R["split"]["n_folds"]) == (1168, 292, 10)
    audit = business.audit_summary()
    assert audit["n_studies"] == 17 and audit["validation"]["single split"] == 9 and audit["uncertainty"]["none"] == 12
    assert audit["beyond_random_split"].get("time or other data", 0) == 0 and audit["search"]["unique_records"] == 149
    ladder = {(r["model"], r["stage"][:2]): r for r in R["ladder"]}
    gain = -ladder[("ridge", "S5")]["diff_vs_S0"] / ladder[("ridge", "S0")]["rmsle_mean"]
    assert 0.08 <= gain <= 0.12 and ladder[("ridge", "S5")]["ci_hi"] < 0                       # "about a tenth", "the interval excludes zero"
    assert ladder[("hgb", "S5")]["ci_lo"] < 0 < ladder[("hgb", "S5")]["ci_hi"]                  # "nothing detectable for gradient boosting"
    steps = R["attribution"]["ridge"]["rmsle_regular"]["steps"]
    assert 0.40 <= steps["rule"]["share_of_total"] < 0.50                                       # "nearly half of the gain"
    assert abs(steps["creation"]["first"]["diff"]) > 5 * abs(steps["creation"]["last"]["diff"])  # "depends on the order"
    rc = R["rfe_cv"]
    assert 0.20 <= rc["k_median"] / np.median(rc["p_cols"]) <= 0.30                             # "about a quarter of the columns"
    P = R["partitions"]
    assert P["n"] - P["differences"]["rfe_minus_full"]["n_below_zero"] > 0.75 * P["n"]          # "worse most of the time"
    assert P["differences"]["ridge_eng_minus_orig"]["n_below_zero"] >= 0.9 * P["n"]             # "the directions hold on new partitions"
    later = R["temporal"]["reference"]["ridge_eng"]["regular"]["ratio_time_to_mean"] - 1
    nbhd = R["grouped"]["ridge_eng"]["regular"]["ratio_of_means"] - 1
    assert 0.08 <= later <= 0.13 and 0.08 <= nbhd <= 0.13                                       # "about a tenth higher"
    assert round(R["segments"]["ratio_other_to_normal_regular"]["ridge_eng"], 1) == 1.7          # "1.7 times as high"
    assert 0.30 <= R["segments"]["share_sq_error_giant"]["ridge_eng"] <= 0.37                    # "about a third of the squared error"
    assert R["leak_controls"]["selection"]["leaky"] < R["leak_controls"]["selection"]["full"]   # "would have shown the subset ahead"
    assert R["negative_control"]["n_intervals_below_zero"] == 0
    path = pipeline.metrics_path("06_deployment")
    if os.path.exists(path) and not pipeline.FAST:                                              # the error band "holds for normal sales, is too narrow for the others"
        with open(path, encoding="utf-8") as f:
            cov = {r["group"]: r for r in json.load(f)["band_coverage"]}
        other = cov["other sales"]
        assert cov["normal sales"]["covered_90"] >= 0.90
        assert other["covered_90"] < 0.90 - 2 * (0.90 * 0.10 / other["holdout_houses"]) ** 0.5


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn(); print(f"passed  {name}")
    print(f"all {len(tests)} tests passed")
