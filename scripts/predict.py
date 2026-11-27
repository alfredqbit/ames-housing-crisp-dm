#!/usr/bin/env python3
"""Score houses with the saved model (CRISP-DM phase 6, Deployment).

    python scripts/predict.py HOUSES.csv [--output PREDICTIONS.csv]

HOUSES.csv needs the 79 predictor columns of the Ames file (other columns, such as Id, are carried along or ignored;
a SalePrice column is not used). Missing values are written NA, as in the original file. For every house the script
prints the predicted price, an empirical 90% band, and flags that say in what way the house lies outside the houses
on which the model was evaluated. Read outputs/models/MODEL_CARD.md before relying on a prediction.

Example:  python scripts/predict.py data/processed/example_new_houses.csv
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import sklearn                                                        # noqa: E402
from threadpoolctl import threadpool_limits                           # noqa: E402

from ames import deployment                                           # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Predict sale prices of Ames houses with the saved ridge model.")
    ap.add_argument("houses", help="CSV file with the 79 predictor columns of the Ames data")
    ap.add_argument("--output", help="write the predictions to this CSV file")
    ap.add_argument("--model", default=deployment.MODEL_FILE, help="model file (default: outputs/models/ames_ridge_engineered.joblib)")
    ap.add_argument("--metadata", default=deployment.META_FILE, help="metadata file of the model")
    args = ap.parse_args()
    try:
        model, meta = deployment.load(args.model, args.metadata)
        if meta["software"]["scikit_learn"] != sklearn.__version__:
            print(f"warning: the model was saved with scikit-learn {meta['software']['scikit_learn']}; this is {sklearn.__version__}. "
                  f"Rebuild it with python scripts/06_deployment.py if loading or predicting fails.", file=sys.stderr)
        with threadpool_limits(limits=1):
            pred, _, flags = deployment.predict_frame(model, deployment.read_houses(args.houses), meta)
    except (FileNotFoundError, ValueError) as e:
        sys.exit(f"error: {e}")
    show = pred[[c for c in ("Id", "predicted_price", "lower_90", "upper_90", "flags") if c in pred.columns]].copy()
    for c in ("predicted_price", "lower_90", "upper_90"):
        show[c] = show[c].map(lambda v: f"${v:,.0f}")
    print(show.to_string(index=False))
    used = [f for f in deployment.FLAGS if flags[f].any()]
    if used:
        print("\nFlags:")
        for f in used:
            print(f"  {f} ({int(flags[f].sum())} of {len(flags)}): {deployment.FLAGS[f]}")
    if args.output:
        pred.to_csv(args.output, index=False, float_format="%.2f", lineterminator="\n")
        print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
