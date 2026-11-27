"""CRISP-DM phase 1, Business Understanding: the project brief as data.

brief()            the problem, the objective, the questions, the rules by which a result counts, the risks
audit_summary()    how published studies of the same data evaluate their models (data/literature_audit/)

The brief is kept as data so that the later phases, the notebooks, and the README quote one source.
"""
import csv
import json
import os
from collections import Counter

from .config import AUDIT, HOLDOUT_SHARE, N_PARTITIONS, N_REPEATS, N_SPLITS, OUTLIER_SQFT, SEED

RESEARCH_QUESTIONS = {
    "RQ1": "How much does each feature-engineering step change the cross-validated error of ridge regression and of gradient boosting, "
           "and which changes exceed resampling variation?",
    "RQ2": "Can recursive feature elimination reduce the engineered feature set without loss of accuracy, and how stable is the selected "
           "set across resamples?",
    "RQ3": "Do the answers replicate when the archived code is rerun, reproduce in a rebuild from the written report and on 100 new "
           "partitions, and generalize to later sales, unseen neighborhoods, and other kinds of sale?",
}

# How a result counts as evidence. The rules are stated here, in phase 1, and applied in phase 5.
SUCCESS_CRITERIA = [
    {"id": "C1", "question": "RQ1", "criterion": "A step or a ladder changes the error only if the corrected 95% interval of the paired fold differences excludes zero.",
     "measure": "RMSLE over 10 shared folds; corrected resampled t interval (Nadeau & Bengio, 2003)"},
    {"id": "C2", "question": "RQ1", "criterion": "Credit for a step is reported in every order of entry, not only in the order of the ladder.",
     "measure": "Shapley value over all 32 combinations of the five steps"},
    {"id": "C3", "question": "RQ2", "criterion": "A selected subset is without loss only if its difference from the full model cannot be told from zero in "
     "cross-validation and does not show a consistent sign over repeated partitions.",
     "measure": "nested recursive feature elimination; 100 partitions"},
    {"id": "C4", "question": "RQ3", "criterion": "Replicable: the archived code, rerun without change, gives the archived numbers.",
     "measure": "configurations and scripted statements that change"},
    {"id": "C5", "question": "RQ3", "criterion": "Reproducible: the direction of a finding holds on new partitions of the data.",
     "measure": "share of 100 partitions with the same sign"},
    {"id": "C6", "question": "RQ3", "criterion": "Generalizable: the error on later years, on unseen neighborhoods, and on other kinds of sale is compared with "
     "the error on random splits of the same size.",
     "measure": "ratio of errors, houses at or below 4,000 sq ft"},
    {"id": "C7", "question": "all", "criterion": "No step that learns from data is fitted outside the resampling, and the evaluation can detect such a leak.",
     "measure": "one scikit-learn pipeline per configuration; leak controls; shuffled prices"},
    {"id": "C8", "question": "all", "criterion": "One command reruns every number, and a rerun gives the same values.",
     "measure": "scripts/run_all.py; scripts/check_reproducibility.py"},
]

RISKS = [
    {"risk": "Information leaks from evaluation rows into preprocessing or selection.", "control": "Every step is a transformer inside one pipeline, "
     "refitted on the training rows of every split; phase 5 measures what a leak would have reported."},
    {"risk": "One hold-out set of 292 houses is a noisy judge.", "control": "Repeated cross-validation with corrected intervals is the basis for "
     "comparisons; the hold-out set is a final check; 100 new partitions show the variation between splits."},
    {"risk": "Four houses above 4,000 sq ft carry about a third of the squared error.", "control": "Every error is reported for all test houses and "
     "for those at or below 4,000 sq ft; the outlier rule removes such houses from training rows only, never from test rows."},
    {"risk": "Credit for a step depends on the order in which the steps are added.", "control": "All 32 combinations of the five steps are scored on the same folds."},
    {"risk": "Results change between runs or machines.", "control": "One seed; all linear algebra on one thread; pinned versions; a script that "
     "compares a rerun with the stored values."},
    {"risk": "A selected feature list is read as the list of features that matter.", "control": "Stability of the selection across folds is reported, and "
     "coefficients and importance are examined under correlation."},
]


def brief():
    return {
        "title": "What feature engineering adds to house-price models on the Ames data, and how far the estimate can be trusted",
        "background": "Models of sale price are used by property tax assessors, mortgage underwriters, and valuation firms (Mayer et al., 2019); "
                      "an error of a few percent is thousands of dollars on one house. Studies of the Ames data report gains from feature "
                      "engineering, most often from one random split scored once, which cannot show whether a gain is larger than the "
                      "variation between one split and the next.",
        "business_objective": "Decide, with evidence that others can rerun, whether a documented sequence of engineered features is worth "
                              "building into a model of sale price, and state where the resulting model can and cannot be trusted.",
        "data_mining_goal": "Estimate how much each step of the feature-engineering sequence changes the out-of-sample error of two models of "
                            "sale price, ridge regression and gradient boosting, with every step fitted inside the resampling, and test "
                            "whether the conclusions replicate, reproduce, and generalize.",
        "research_questions": RESEARCH_QUESTIONS,
        "success_criteria": SUCCESS_CRITERIA,
        "resources": {"data": "1,460 sales of residential property in Ames, Iowa, 2006 to 2010 (Kaggle training file; De Cock, 2011)",
                      "computing": "two processor cores; a complete run takes about 35 minutes", "software": "Python 3.13 and scikit-learn (requirements.txt)"},
        "constraints": ["One city and five years of sales: nothing here tests another market.",
                        "The 1,459 houses of the Kaggle test file have no public prices and are not used.",
                        "The repeated partitions resample the same 1,460 houses; they show sensitivity to the split, not performance on an independent sample."],
        "risks": RISKS,
        "protocol_fixed_in_advance": {"seed": SEED, "holdout_share": HOLDOUT_SHARE, "cv": f"{N_SPLITS}-fold, {N_REPEATS} repetition(s), shared by all configurations",
                                      "outlier_rule_sqft": OUTLIER_SQFT, "partitions": N_PARTITIONS, "target": "log(1 + sale price)",
                                      "main_metric": "RMSLE (root mean squared error of log price); MAE in dollars reported with it"},
        "plan": {"1 Business Understanding": "this brief; how published studies evaluate (literature audit)",
                 "2 Data Understanding": "size, types, missing values, price, anomalies, relationships that shaped the design",
                 "3 Data Preparation": "development and hold-out sets; the feature ladder S0 to S5 as pipeline transformers; processed files",
                 "4 Modeling": "ridge regression and gradient boosting on every rung; credit by order; nested feature selection",
                 "5 Evaluation": "hold-out set; leak and negative controls; replication, new partitions, later years, neighborhoods, kinds of sale",
                 "6 Deployment": "the fitted model with input checks, a model card, and a command-line scorer"},
    }


def audit_summary():
    """Counts from the audit of published studies of the Ames data (one row per study in audit.csv)."""
    path = os.path.join(AUDIT, "audit.csv")
    if not os.path.exists(path):
        return None
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = {"n_studies": len(rows)}
    for col in ("validation", "resampling_repeated", "preprocessing", "uncertainty", "beyond_random_split", "code_link"):
        out[col] = dict(Counter(r[col] for r in rows).most_common())
    summary = os.path.join(AUDIT, "search_summary.json")
    if os.path.exists(summary):
        with open(summary, encoding="utf-8") as f:
            S = json.load(f)
        out["search"] = {k: S[k] for k in ("search_date", "window", "records_identified", "unique_records", "kept_for_retrieval", "full_text_read", "included") if k in S}
    return out
