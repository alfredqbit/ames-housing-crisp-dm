"""Compare the results of a rerun of the archived Assignment 3 pipeline with the archived results, value by value.
usage: python3 compare_rerun.py archived.json rerun.json [out.json]
Every leaf of the two JSON trees is compared. Numbers are called identical when they are equal as printed in the
file (JSON keeps 16 to 17 significant digits). Wall-clock timings are expected to differ and are listed apart."""
import json, sys, math

def leaves(o, path=""):
    if isinstance(o, dict):
        for k in o: yield from leaves(o[k], f"{path}/{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o): yield from leaves(v, f"{path}[{i}]")
    else:
        yield path, o

def is_timing(path):
    return any(t in path for t in ("fit_s", "_seconds", "/time", "timing", "elapsed"))

def compare(a_path, b_path):
    A, B = json.load(open(a_path)), json.load(open(b_path))
    la, lb = dict(leaves(A)), dict(leaves(B))
    keys = sorted(set(la) | set(lb))
    out = {"n_leaves": len(keys), "only_archived": [k for k in keys if k not in lb], "only_rerun": [k for k in keys if k not in la],
           "n_numeric": 0, "n_numeric_identical": 0, "n_text": 0, "n_text_identical": 0, "different": [], "max_abs_diff_non_timing": 0.0}
    for k in keys:
        if k not in la or k not in lb: continue
        a, b = la[k], lb[k]
        num = isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool)
        if num:
            out["n_numeric"] += 1
            same = (a == b) or (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b))
            out["n_numeric_identical"] += same
            if not same:
                out["different"].append({"path": k, "archived": a, "rerun": b, "timing": is_timing(k)})
                if not is_timing(k): out["max_abs_diff_non_timing"] = max(out["max_abs_diff_non_timing"], abs(a - b))
        else:
            out["n_text"] += 1; same = a == b; out["n_text_identical"] += same
            if not same: out["different"].append({"path": k, "archived": a, "rerun": b, "timing": is_timing(k)})
    out["n_different"] = len(out["different"]); out["n_different_timing"] = sum(d["timing"] for d in out["different"])
    out["n_different_non_timing"] = out["n_different"] - out["n_different_timing"]
    return out

if __name__ == "__main__":
    r = compare(sys.argv[1], sys.argv[2])
    if len(sys.argv) > 3: json.dump(r, open(sys.argv[3], "w"), indent=1)
    print({k: v for k, v in r.items() if k != "different"})
    for d in r["different"][:40]: print("  ", d)


def summarize(a_path, b_path):
    """A compact summary of compare(): counts, and what changed in the headline metric (cross-validated RMSLE) of
    the 90 configurations and of the twelve rungs of the feature-engineering ladder."""
    r = compare(a_path, b_path)
    A, B = json.load(open(a_path)), json.load(open(b_path))
    out = {k: v for k, v in r.items() if not isinstance(v, (list, dict))}
    cfg = sorted(A["all_configs"])
    d = {c: B["all_configs"][c]["rmsle_mean"] - A["all_configs"][c]["rmsle_mean"] for c in cfg}
    top = sorted(d, key=lambda c: -abs(d[c]))
    out.update({"n_configs": len(cfg), "n_configs_rmsle_identical": sum(v == 0 for v in d.values()),
                "n_configs_rmsle_same_4dp": sum(round(A["all_configs"][c]["rmsle_mean"], 4) == round(B["all_configs"][c]["rmsle_mean"], 4) for c in cfg),
                "max_abs_rmsle_diff": abs(d[top[0]]), "max_abs_rmsle_diff_config": top[0],
                "largest_rmsle_diffs": [{"config": c, "archived": A["all_configs"][c]["rmsle_mean"], "rerun": B["all_configs"][c]["rmsle_mean"], "diff": d[c]} for c in top[:5]],
                "n_configs_diff_above_1e-10": sum(abs(v) > 1e-10 for v in d.values()),
                "ladder": [{"model": a["model"], "stage": a["stage"], "archived": a["rmsle_mean"], "rerun": b["rmsle_mean"], "diff": b["rmsle_mean"] - a["rmsle_mean"]}
                           for a, b in zip(A["ladder"], B["ladder"])],
                "max_abs_dollar_diff": max((abs(x["rerun"] - x["archived"]) for x in r["different"] if not x["timing"] and "mae_usd" in x["path"]), default=0.0),
                "non_timing_examples": [x for x in r["different"] if not x["timing"]][:12],
                "versions_archived": A.get("versions"), "versions_rerun": B.get("versions")})
    return out
