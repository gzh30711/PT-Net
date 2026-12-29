from __future__ import annotations

import numpy as np


def segmentation_metrics(prob: np.ndarray, target: np.ndarray, valid: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    if prob.shape != target.shape or prob.shape != valid.shape or not valid.any():
        raise ValueError("Expected equal shapes and at least one valid pixel")
    valid_bool = valid.astype(bool)
    y = target[valid_bool].astype(bool)
    p = prob[valid_bool]
    pred = p >= threshold
    tp = np.logical_and(pred, y).sum()
    tn = np.logical_and(~pred, ~y).sum()
    fp = np.logical_and(pred, ~y).sum()
    fn = np.logical_and(~pred, y).sum()
    eps = 1e-8
    dice = (2 * tp + eps) / (2 * tp + fp + fn + eps)
    iou = (tp + eps) / (tp + fp + fn + eps)
    sensitivity = (tp + eps) / (tp + fn + eps)
    specificity = (tn + eps) / (tn + fp + eps)
    precision = (tp + eps) / (tp + fp + eps)
    accuracy = (tp + tn + eps) / (tp + tn + fp + fn + eps)
    return dict(dice=float(dice), iou=float(iou), sensitivity=float(sensitivity),
                specificity=float(specificity), precision=float(precision), accuracy=float(accuracy))


def summarize(rows: list[dict[str, float]]) -> dict[str, float]:
    keys = rows[0].keys()
    result: dict[str, float] = {}
    for key in keys:
        values = np.asarray([row[key] for row in rows], dtype=np.float64)
        result[f"{key}_mean"] = float(np.nanmean(values))
        result[f"{key}_std"] = float(np.nanstd(values, ddof=1)) if len(values) > 1 else 0.0
    return result
