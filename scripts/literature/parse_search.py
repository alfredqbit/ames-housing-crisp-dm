"""Parse the saved search responses (untrusted JSON, read as data), merge and de-duplicate the records, and print them for screening.
usage: python scripts/literature/parse_search.py   (reads data/literature_audit/responses/, writes search_records.json there)"""
import json, re, os
HERE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "literature_audit"))   # the folder of the audit files
F = os.path.join(HERE, "responses") + os.sep
def load(name):
    s = open(F + name, encoding="utf-8").read()
    i = s.find("{"); obj, _ = json.JSONDecoder().raw_decode(s[i:])
    return obj
recs = {}
def key(doi, title):
    return (doi or "").lower().replace("https://doi.org/", "") or re.sub(r"[^a-z0-9]+", "", (title or "").lower())[:80]
src = {"OA_housing": "openalex_ames_housing.json", "OA_houseprice": "openalex_ames_house_price.json"}
counts = {}
for tag, fn in src.items():
    o = load(fn); counts[tag] = (o["meta"]["count"], len(o["results"]))
    for r in o["results"]:
        k = key(r.get("doi"), r.get("title"))
        d = recs.setdefault(k, {"doi": (r.get("doi") or "").replace("https://doi.org/", ""), "title": r.get("title"), "year": r.get("publication_year"), "type": r.get("type"), "cited": r.get("cited_by_count"), "src": []})
        d["src"].append(tag)
o = load("crossref_title.json"); items = o["message"]["items"]; counts["CR_title"] = (o["message"]["total-results"], len(items))
for r in items:
    t = (r.get("title") or [""])[0]; y = (r.get("issued", {}).get("date-parts") or [[None]])[0][0]
    k = key(r.get("DOI"), t)
    d = recs.setdefault(k, {"doi": r.get("DOI", ""), "title": t, "year": y, "type": r.get("type"), "cited": None, "src": []})
    d["src"].append("CR_title"); d.setdefault("container", (r.get("container-title") or [""])[0])
print("counts (total matches, items returned):", counts, "| unique records:", len(recs))
json.dump(recs, open(os.path.join(HERE, "search_records.json"), "w", encoding="utf-8", newline="\n"), indent=1)
for i, (k, d) in enumerate(sorted(recs.items(), key=lambda kv: (-(kv[1]["year"] or 0), kv[1]["title"] or "")), 1):
    print(f"{i:3d} | {d['year']} | {d['type'][:12] if d['type'] else '':12s} | c{d['cited'] if d['cited'] is not None else '-':>3} | {'+'.join(s[:5] for s in d['src']):17s} | {d['doi'][:38]:38s} | {(d['title'] or '')[:120]}")
