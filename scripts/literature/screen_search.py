"""Title screening of the merged search records with rules that can be re-applied (see search_protocol.md).
usage: python scripts/literature/screen_search.py   (reads data/literature_audit/search_records.json; writes screening.csv and
retrieval_order.json, the random retrieval order with seed 7255, in the same folder)"""
import json, re, csv, random, os
HERE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "literature_audit"))   # the folder of the audit files
recs = json.load(open(os.path.join(HERE, "search_records.json"), encoding="utf-8"))
TYPES_OK = {"article", "conference-paper", "journal-article", "proceedings-article"}
TOPIC = re.compile(r"\b(hous(e|es|ing)|home|homes|real estate|property|properties)\b", re.I)
PRICE = re.compile(r"\b(price|prices|pricing|valuation|appraisal|value|values)\b", re.I)
AMES = re.compile(r"\bames\b", re.I)
OTHER_PLACE = re.compile(r"\b(Boston|Beijing|Guangzhou|Karachi|Yogyakarta|Colombia|Petaling|Malaysia|Kurdistan|Iraq|Des Moines|U\.S\.|US prediction|Urban)\b")
NON_ENGLISH = re.compile(r"[Ѐ-ӿ]|\b(Análise|Analisando|Comparação)\b")
rows = []
for k, d in recs.items():
    t = d["title"] or ""; ty = d["type"] or ""
    in_oa = any(s.startswith("OA") for s in d["src"])
    if ty not in TYPES_OK: dec, why = "exclude", f"E1 type ({ty})"
    elif not (2019 <= (d["year"] or 0) <= 2026): dec, why = "exclude", "E1 year outside 2019 to 2026"
    elif NON_ENGLISH.search(t): dec, why = "exclude", "E5 title not in English"
    elif "WITHDRAWN" in t: dec, why = "exclude", "E4 withdrawn"
    elif AMES.search(t): dec, why = "keep", "title names Ames"
    elif OTHER_PLACE.search(t): dec, why = "exclude", "E2 title names another market"
    elif not (TOPIC.search(t) and PRICE.search(t)): dec, why = "exclude", "E3 title is not about house price prediction"
    elif in_oa: dec, why = "keep", "house-price title; Ames and housing in title or abstract (OpenAlex)"
    else: dec, why = "exclude", "E2 Crossref-only record whose title does not name Ames (data unknown)"
    rows.append(dict(key=k, doi=d["doi"], year=d["year"], type=ty, cited=d["cited"], sources="+".join(d["src"]), decision=dec, reason=why, title=t))
rows.sort(key=lambda r: (r["decision"], r["reason"], -(r["year"] or 0), r["title"]))
with open(os.path.join(HERE, "screening.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
from collections import Counter
print(Counter(r["decision"] for r in rows)); print(Counter(r["reason"].split(" (")[0] for r in rows if r["decision"] == "exclude"))
keep = sorted([r for r in rows if r["decision"] == "keep"], key=lambda r: r["key"])
rng = random.Random(7255); order = keep[:]; rng.shuffle(order)
json.dump([r["key"] for r in order], open(os.path.join(HERE, "retrieval_order.json"), "w", encoding="utf-8", newline="\n"), indent=0)
print("\nkept:", len(keep), "| with DOI:", sum(bool(r["doi"]) for r in keep))
for i, r in enumerate(order, 1): print(f"{i:2d} | {r['year']} | {r['type'][:10]:10s} | c{str(r['cited']):>4} | {r['doi'][:40]:40s} | {r['title'][:105]}")
print("\nexcluded as E3 (check by eye):")
for r in rows:
    if r["reason"].startswith("E3"): print("   ", r["year"], "|", r["title"][:110])
