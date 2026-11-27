"""Does the numerical kernel of the linear algebra library change the results? Prints the cross-validated RMSLE of three
ridge configurations (and, with --hgb, one boosting configuration) of the feature ladder with 17 significant digits.

    OPENBLAS_CORETYPE=<kernel> OPENBLAS_NUM_THREADS=<n> python scripts/experiments/kernel_sensitivity.py

Run it through run_kernel_sensitivity.py, which starts one process per kernel and thread count."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np                                                    # noqa: E402

from ames import data, metrics, preparation                           # noqa: E402

raw, X, y_price, y_log = data.load()
idx_dev, idx_hold = data.stratified_split(y_price)
X_dev = X.iloc[idx_dev].reset_index(drop=True); y_dev = y_log.iloc[idx_dev].to_numpy()
folds = metrics.cv_folds(len(X_dev))
out = {"kernel": os.environ.get("OPENBLAS_CORETYPE", "auto"), "threads": os.environ.get("OPENBLAS_NUM_THREADS", "auto")}
configs = [("ridge_S0", "S0 original", preparation.ridge_model), ("ridge_S3", "S3 +feature creation", preparation.ridge_model), ("ridge_S5", "S5 +outlier removal", preparation.ridge_model)]
if "--hgb" in sys.argv:
    configs.append(("hgb_S5", "S5 +outlier removal", preparation.hgb_model))
for name, stage, model in configs:
    r = metrics.cross_validate(preparation.pipeline_for(preparation.STAGES[stage], model()), X_dev, y_dev, folds, drop=preparation.DROP[stage])
    out[name] = float(np.mean(r["rmsle"]))
print(json.dumps(out))
