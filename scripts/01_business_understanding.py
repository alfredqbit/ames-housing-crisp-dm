#!/usr/bin/env python3
"""CRISP-DM phase 1: Business Understanding.

States what the project is for before any data are read: the problem, the objective, the three research questions,
the rules by which a result will count as evidence, the risks and their controls, and the evaluation protocol
(seed, split, folds), which is fixed here and used unchanged by every later phase. It also summarizes how published
studies of the same data evaluate their models (data/literature_audit/), which is the reason for the design.

    python scripts/01_business_understanding.py        a few seconds

Writes outputs/metrics/01_business_understanding.json and outputs/tables/01_*.csv.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from threadpoolctl import threadpool_limits                           # noqa: E402

from ames import business, pipeline                                   # noqa: E402
from ames.pipeline import log                                         # noqa: E402

NAME = "01_business_understanding"


def main():
    with threadpool_limits(limits=1):
        env = pipeline.environment()
    B = business.brief()
    out = {"meta": pipeline.protocol(), "environment": env, "brief": B}
    audit = business.audit_summary()
    if audit:
        out["literature_audit"] = audit
    log("wrote " + os.path.relpath(pipeline.write_metrics(NAME, out)))
    pipeline.table("01_research_questions", [{"question": k, "text": v} for k, v in B["research_questions"].items()])
    pipeline.table("01_success_criteria", B["success_criteria"])
    pipeline.table("01_risks_and_controls", B["risks"])
    pipeline.table("01_protocol", [{"setting": k, "value": v} for k, v in out["meta"].items()])
    if audit:
        rows = [{"aspect": col, "category": k, "studies": v, "of": audit["n_studies"]}
                for col in ("validation", "resampling_repeated", "preprocessing", "uncertainty", "beyond_random_split", "code_link") for k, v in audit[col].items()]
        pipeline.table("01_literature_audit", rows)
        log(f"literature audit: {audit['n_studies']} studies; validation designs {audit['validation']}")
    log("objective: " + B["data_mining_goal"])
    log("wrote outputs/tables/01_research_questions, 01_success_criteria, 01_risks_and_controls, 01_protocol" + (", 01_literature_audit" if audit else ""))


if __name__ == "__main__":
    main()
