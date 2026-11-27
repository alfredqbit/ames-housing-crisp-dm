"""Plumbing shared by the six phase scripts: the data and the split in memory, the metrics files, and the small
cache through which one phase hands fitted objects to the next.

Each phase is a separate process. What a later phase needs from an earlier one travels through files:

    outputs/metrics/NN_<phase>.json    the numbers of the phase (versioned)
    outputs/cache/NN_<phase>.joblib    Python objects of the phase, such as per-fold predictions (not versioned)

The split and the folds are not stored: they follow from the data file and the seed, so every phase rebuilds them.
"""
import hashlib
import json
import os
import platform
import sys
import time
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from threadpoolctl import threadpool_info

from . import __version__, data, metrics
from .config import (CACHE, DATA, DATA_SHA256, FAST, FIGURES, LOGS, METRICS, MODELS, N_BOOT, N_GROUP_REPEATS, N_JOBS, N_PARTITIONS,
                     N_REPEATS, N_SPLITS, N_TIME_REFERENCE, OUTLIER_SQFT, PROCESSED, SEED, SUFFIX, TABLES)

PHASES = ["01_business_understanding", "02_data_understanding", "03_data_preparation", "04_modeling", "05_evaluation", "06_deployment"]
# The keys of outputs/metrics/results.json, the single file that holds every number reported in the paper, by phase
RESULT_KEYS = {
    "01_business_understanding": ["meta", "environment"],
    "02_data_understanding": ["eda"],
    "03_data_preparation": ["split"],
    "04_modeling": ["ladder", "ladder_learners", "ladder_steps", "attribution", "boosting_settings", "rfe_cv", "rfe_cv_folds"],
    "05_evaluation": ["holdout", "holdout_diffs", "holdout_worst", "rfe_holdout", "leak_controls", "negative_control", "collinearity", "importance",
                      "power", "segments", "partitions", "temporal", "grouped", "split_comparison", "a3_rerun", "kernel_sensitivity"],
}
_T0 = time.time()


def log(msg):
    print(f"[{time.time() - _T0:7.1f} s] {msg}", flush=True)


def ensure_dirs():
    for d in (METRICS, TABLES, FIGURES, MODELS, LOGS, CACHE, PROCESSED):
        os.makedirs(d, exist_ok=True)


def load_context():
    """The data, the development/hold-out split, and the folds, exactly as every phase uses them."""
    raw, X, y_price, y_log = data.load()
    y = y_log.to_numpy()
    idx_dev, idx_hold = data.stratified_split(y_price)
    X_dev, X_hold = X.iloc[idx_dev].reset_index(drop=True), X.iloc[idx_hold].reset_index(drop=True)
    y_dev, y_hold = y[idx_dev], y[idx_hold]
    folds = metrics.cv_folds(len(X_dev))
    return SimpleNamespace(raw=raw, X=X, y_price=y_price, y=y, idx_dev=idx_dev, idx_hold=idx_hold, X_dev=X_dev, X_hold=X_hold,
                           y_dev=y_dev, y_hold=y_hold, folds=folds)


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    return o


def protocol():
    """The settings of the evaluation protocol, as fixed before any model was fitted."""
    return {"seed": SEED, "fast": FAST, "n_splits": N_SPLITS, "n_repeats": N_REPEATS, "n_partitions": N_PARTITIONS, "n_boot": N_BOOT,
            "n_time_reference": N_TIME_REFERENCE, "n_group_repeats": N_GROUP_REPEATS, "outlier_sqft": OUTLIER_SQFT,
            "data_file": os.path.basename(DATA), "data_sha256": DATA_SHA256, "n_jobs": N_JOBS, "blas_threads": 1}


def environment():
    """Versions, processor, and the numerical libraries in use. Call it inside threadpool_limits(limits=1)."""
    cpu = ""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            cpu = next((line.split(":", 1)[1].strip() for line in f if line.startswith("model name")), "")
    except OSError:
        cpu = platform.processor()                                   # Windows and macOS have no /proc/cpuinfo
    blas = [{k: d.get(k) for k in ("user_api", "internal_api", "version", "threading_layer", "architecture", "num_threads")} for d in threadpool_info()]
    blas.sort(key=lambda d: json.dumps(d, sort_keys=True))          # the order in which the libraries are found varies from process to process
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__, "scikit_learn": sklearn.__version__,
            "platform": platform.platform(), "machine": platform.machine(), "cpu": cpu, "cpu_count": os.cpu_count(), "thread_pools_inside_limit": blas,
            "package": __version__}


def metrics_path(name):
    return os.path.join(METRICS, f"{name}{SUFFIX}.json")


def write_metrics(name, obj):
    ensure_dirs()
    with open(metrics_path(name), "w", encoding="utf-8", newline="\n") as f:
        json.dump(jsonable(obj), f, indent=1, sort_keys=True)
    return metrics_path(name)


def read_metrics(name):
    path = metrics_path(name)
    if not os.path.exists(path):
        sys.exit(f"{os.path.relpath(path)} is missing: run the earlier phases first (python scripts/run_all.py runs all six in order).")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_state(name, obj):
    ensure_dirs()
    joblib.dump(obj, os.path.join(CACHE, f"{name}{SUFFIX}.joblib"), compress=3)


def load_state(name):
    path = os.path.join(CACHE, f"{name}{SUFFIX}.joblib")
    if not os.path.exists(path):
        sys.exit(f"{os.path.relpath(path)} is missing: run scripts/{name}.py first. The cache is not versioned, so a fresh clone "
                 f"has to run phase 04 before phase 05.")
    return joblib.load(path)


def merge_results():
    """Collect the keys of results.json from the phase files that exist. Returns (results, missing phases)."""
    R, missing = {}, []
    for phase, keys in RESULT_KEYS.items():
        path = metrics_path(phase)
        if not os.path.exists(path):
            missing.append(phase)
            continue
        with open(path, encoding="utf-8") as f:
            P = json.load(f)
        for k in keys:
            if k in P:
                R[k] = P[k]
    return R, missing


def write_results():
    R, missing = merge_results()
    out = metrics_path("results")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(R, f, indent=1, sort_keys=True)
    return out, missing


def table(name, rows, columns=None):
    """Write a list of dicts as outputs/tables/<name>.csv and return the data frame."""
    ensure_dirs()
    df = pd.DataFrame(rows, columns=columns)
    df.to_csv(os.path.join(TABLES, f"{name}{SUFFIX}.csv"), index=False, lineterminator="\n")
    return df


def sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()
