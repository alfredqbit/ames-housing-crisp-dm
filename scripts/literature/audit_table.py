"""The structured search behind the problem statement of the project (CRISP-DM phase 1): counts at each stage and
the coded studies. The codes were assigned by reading the full text of each study; the article texts are not
redistributed here.
usage: python scripts/literature/audit_table.py   (writes audit.csv and search_summary.json in data/literature_audit/)"""
import csv, json, os
HERE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "literature_audit"))   # the folder of the audit files
# retrieval order (seed 7255) -> outcome for all 45 records that passed title screening
NOT_READ = {
 3: "no DOI in the record", 14: "no DOI in the record",
 4: "IEEE Xplore page returned no text", 9: "IEEE Xplore page returned no text", 10: "IEEE Xplore page returned no text", 16: "IEEE Xplore page returned no text",
 17: "IEEE Xplore page returned no text", 26: "IEEE Xplore page returned no text", 27: "IEEE Xplore page returned no text", 28: "IEEE Xplore page returned no text",
 29: "IEEE Xplore page returned no text", 30: "IEEE Xplore page returned no text", 40: "IEEE Xplore (DOI resolved there; not fetched)", 42: "IEEE Xplore (DOI resolved there; not fetched)",
 15: "publisher paywall (abstract only)", 22: "publisher paywall (abstract only)", 25: "publisher paywall (abstract only)", 38: "publisher paywall (abstract only)",
 7: "site returned a placeholder page", 20: "PDF rate-limited, then fetch not permitted (abstract only)", 24: "PDF server error (abstract only)", 32: "PDF text not extractable (abstract only)",
 35: "site error", 36: "site rules for automated access unreadable", 39: "site rules for automated access unreadable", 41: "anti-bot challenge page", 44: "PDF returned as unreadable bytes",
}
EXCLUDED_AT_ELIGIBILITY = {11: "review article; fits no model to the Ames data"}
# included studies: order -> (citation label, DOI, data, validation, preprocessing scope, uncertainty, beyond random split, code link, metrics)
S = {
 1: ("Mahajan et al. (2026)", "10.70917/ijcisim-2026-4497", "Kaggle 1,460", "single split", "not reported", "none", "no", "no", "R2, RMSE, MAE"),
 2: ("Ye (2024)", "10.54254/2755-2721/55/20241483", "Kaggle (1,121 rows kept)", "single split", "whole data before split", "none", "no", "no", "MAE, RMSLE, RMSE, R2"),
 5: ("Xiao (2025)", "10.54097/xbqqjf85", "Kaggle 1,460", "k-fold CV", "inside pipeline", "test or interval", "no", "no", "R2, RMSE, MAE"),
 6: ("Ren (2024)", "10.54254/2754-1169/85/20240870", "Kaggle 1,460", "not reported", "not reported", "none", "no", "no", "MSE"),
 8: ("Zhao (2025)", "10.62051/e9x5cc73", "1,000 rows", "single split", "not reported", "none", "no", "no", "MSE, RMSE, R2"),
 12: ("Han (2023)", "10.54691/bcpbm.v38i.4014", "Kaggle 1,460 + test file", "k-fold CV", "whole data before split", "spread only", "Kaggle leaderboard", "no", "RMSLE"),
 13: ("Tang (2023)", "10.54254/2754-1169/50/20230596", "Kaggle (1,183 rows kept)", "none (in-sample)", "no split", "coefficients only", "no", "no", "R2, AIC, BIC"),
 18: ("Khan et al. (2026)", "10.53560/ppasa(63-2)708", "De Cock 2,930", "k-fold CV", "not reported", "test or interval", "no", "no", "R2, RMSE, MAPE, RMSLE"),
 19: ("Wang, Z. (2024)", "10.54254/2755-2721/45/20241031", "Kaggle 1,460", "single split", "not reported", "none", "no", "no", "RMSE, adjusted R2"),
 21: ("Wang, R. (2026)", "10.54254/2753-8818/2026.dl34409", "2,930", "k-fold CV", "not reported", "spread only", "no", "no", "R2, MSE, RMSE, MAE, MAPE"),
 23: ("Bai & Chen (2023)", "10.23977/autml.2023.040103", "Kaggle (>1,400)", "single split", "not reported", "none", "no", "no", "R, MSE"),
 31: ("Zhou, X. (2023)", "10.54097/hset.v39i.6638", "Kaggle", "not reported", "not reported", "none", "no", "no", "RMSE"),
 33: ("Zhou, C. (2024)", "10.54254/2755-2721/46/20241300", "Kaggle 1,460", "single split", "not reported", "none", "no", "no", "R2, MAE, MSE"),
 34: ("Sharma et al. (2024)", "10.3390/analytics3010003", "De Cock 2,930", "not reported", "not reported", "none", "no", "yes", "R2, MAE, MSE, RMSE"),
 37: ("Zhang (2023)", "10.56397/jwe.2023.09.03", "Kaggle 2,919", "single split", "whole data before split", "none", "no", "no", "RMSE"),
 43: ("Liang (2023)", "10.54097/hbem.v21i.14541", "2,930 (Kaggle copy)", "single split", "whole data before split", "none", "no", "no", "MAE"),
 45: ("Tripathi et al. (2025)", "10.63503/c.acset.2025.20", "Kaggle 1,460", "single split", "whole data before split", "none", "no", "no", "MAE, RMSE, R2"),
}
assert len(NOT_READ) + len(EXCLUDED_AT_ELIGIBILITY) + len(S) == 45 and not (set(NOT_READ) & set(S)) and sorted(set(NOT_READ) | set(S) | set(EXCLUDED_AT_ELIGIBILITY)) == list(range(1, 46))
# Retrieval-order numbers of the included studies that repeated their resampling (repeated cross-validation or several
# random splits): none did. The code "no" for each study comes from reading its methods section. (A second check, a
# search of the saved article texts for the words that would signal a repetition, is not part of this repository,
# because the texts are not redistributed.)
REPEATED = set()
assert REPEATED <= set(S)
cols = ["order", "study", "doi", "data", "validation", "resampling_repeated", "preprocessing", "uncertainty", "beyond_random_split", "code_link", "metrics"]
with open(os.path.join(HERE, "audit.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(cols)
    for k in sorted(S): w.writerow([k] + list(S[k][:4]) + ["yes" if k in REPEATED else "no"] + list(S[k][4:]))
n = len(S)
def count(col, val): return sum(1 for v in S.values() if v[col] == val)
def upper95(k, n):      # one-sided exact (Clopper-Pearson) 95% upper bound for a proportion with k = 0 successes: 1 - 0.05^(1/n)
    assert k == 0; return 1 - 0.05 ** (1 / n)
summ = {
 "search_date": "2026-11-27", "window": "2019-01-01 to 2026-11-27",
 "queries": {"openalex_ames_housing": 84, "openalex_ames_house_price": 48, "crossref_title_first60": 60, "crossref_total_matches": 589134},
 "records_identified": 192, "unique_records": 149, "excluded_at_title": 104, "kept_for_retrieval": 45,
 "title_exclusions": {"type": 32, "year": 1, "crossref_only_title_without_ames": 32, "not_house_price_title": 27, "other_market": 9, "non_english_title": 3},
 "not_read": len(NOT_READ), "not_read_reasons": {"no DOI": 2, "IEEE Xplore": 12, "paywall": 4, "site or file problems": 9},
 "full_text_read": 45 - len(NOT_READ), "excluded_at_eligibility": len(EXCLUDED_AT_ELIGIBILITY), "included": n,
 "validation": {v: count(3, v) for v in ["single split", "k-fold CV", "none (in-sample)", "not reported"]},
 "repeated_resampling": len(REPEATED),
 "preprocessing": {v: count(4, v) for v in ["inside pipeline", "whole data before split", "no split", "not reported"]},
 "uncertainty": {v: count(5, v) for v in ["test or interval", "spread only", "coefficients only", "none"]},
 "beyond": {v: count(6, v) for v in ["time or other data", "Kaggle leaderboard", "no"]},
 "code_link": count(7, "yes"),
 "metric_counts": {m: sum(1 for v in S.values() if m in [x.strip() for x in v[8].split(",")]) for m in ["RMSE", "R2", "MAE", "MSE", "RMSLE", "MAPE"]},
 "upper95_zero_of_n": upper95(0, n),
}
assert sum(summ["validation"].values()) == n and sum(summ["preprocessing"].values()) == n and sum(summ["uncertainty"].values()) == n and sum(summ["beyond"].values()) == n
assert 84 + 48 + 60 == summ["records_identified"] and sum(summ["title_exclusions"].values()) == 104 and 149 - 104 == 45 and sum(summ["not_read_reasons"].values()) == len(NOT_READ)
json.dump(summ, open(os.path.join(HERE, "search_summary.json"), "w", encoding="utf-8", newline="\n"), indent=1)
print(json.dumps(summ, indent=1))
