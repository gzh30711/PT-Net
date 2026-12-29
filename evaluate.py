"""Evaluate binary segmentation probability maps stored in NumPy archives."""
import argparse
import json
import numpy as np
from metrics import segmentation_metrics, summarize


def evaluate(path, threshold=0.5):
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")
    with np.load(path, allow_pickle=False) as data:
        prob, target = data["prob"], data["target"]
        valid = data["valid"] if "valid" in data else np.ones_like(target, dtype=bool)
    if prob.ndim != 2 or prob.dtype.kind not in "buif" or not np.all((prob >= 0) & (prob <= 1)):
        raise ValueError("Expected a 2D probability map with values in [0, 1].")
    for mask in (target, valid):
        if not np.isin(mask, [0, 1, 255]).all():
            raise ValueError("Masks must contain only 0, 1 or 255.")
    return segmentation_metrics(prob, target, valid, threshold)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", help="One .npz archive per image")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    rows = []
    for index, path in enumerate(args.files, 1):
        try:
            rows.append(evaluate(path, args.threshold))
        except (ValueError, KeyError, OSError, TypeError) as error:
            parser.error(f"Input {index}: {error}")
    print(json.dumps({"threshold": args.threshold, "images": rows,
                      "summary": summarize(rows)}, indent=2, allow_nan=False))
