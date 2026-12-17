"""Classification / regression metrics in pure numpy.

Deliberately dependency-free (no scikit-learn) so the training environment stays at
torch + numpy + h5py -- see training/requirements.txt.

Python 3.13 compatible.
"""

from __future__ import annotations

import numpy as np


def confusion(y_true, score, threshold: float = 0.5) -> dict:
    """Confusion counts and derived rates at a fixed decision threshold."""
    y = np.asarray(y_true).ravel() > 0.5
    p = np.asarray(score).ravel() >= threshold
    tp = int(np.sum(y & p))
    fp = int(np.sum(~y & p))
    fn = int(np.sum(y & ~p))
    tn = int(np.sum(~y & ~p))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    n = tp + fp + fn + tn
    return {
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "n": n,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float((tp + tn) / n) if n else 0.0,
        "fpr": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "tnr": float(tn / (fp + tn)) if (fp + tn) else 0.0,
        "balanced_accuracy": float(
            0.5 * (recall + (tn / (fp + tn) if (fp + tn) else 0.0))
        ),
    }


def roc_auc(y_true, score) -> float:
    """ROC-AUC via the rank (Mann-Whitney U) identity, with correct tie handling.

    Returns NaN when one of the two classes is absent.
    """
    y = np.asarray(y_true).ravel() > 0.5
    s = np.asarray(score, dtype=np.float64).ravel()
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    # Average ranks within tie groups (ranks are 1-based).
    ranks = np.empty(s.size, dtype=np.float64)
    i = 0
    while i < s.size:
        j = i
        while j + 1 < s.size and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        ranks[i : j + 1] = 0.5 * (i + j) + 1.0
        i = j + 1
    rank_of = np.empty(s.size, dtype=np.float64)
    rank_of[order] = ranks
    sum_pos = float(rank_of[y].sum())
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def roc_curve(y_true, score, max_points: int = 512):
    """Return ``(fpr, tpr, thresholds)`` for the ROC curve, thinned to ``max_points``."""
    y = np.asarray(y_true).ravel() > 0.5
    s = np.asarray(score, dtype=np.float64).ravel()
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        empty = np.array([], dtype=np.float64)
        return empty, empty, empty

    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    tps = np.cumsum(y_sorted)
    fps = np.cumsum(~y_sorted)
    # Keep only the last index of each tied score group.
    distinct = np.flatnonzero(np.diff(s_sorted)) if s_sorted.size > 1 else np.array([], int)
    idx = np.r_[distinct, s_sorted.size - 1]
    tpr = np.r_[0.0, tps[idx] / n_pos]
    fpr = np.r_[0.0, fps[idx] / n_neg]
    thr = np.r_[np.inf, s_sorted[idx]]

    if tpr.size > max_points:
        keep = np.unique(
            np.r_[0, np.linspace(0, tpr.size - 1, max_points - 1).astype(int), tpr.size - 1]
        )
        tpr, fpr, thr = tpr[keep], fpr[keep], thr[keep]
    return fpr, tpr, thr


def average_precision(y_true, score) -> float:
    """Area under the precision-recall curve (step interpolation)."""
    y = np.asarray(y_true).ravel() > 0.5
    s = np.asarray(score, dtype=np.float64).ravel()
    n_pos = int(y.sum())
    if n_pos == 0 or n_pos == y.size:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    tps = np.cumsum(y_sorted)
    fps = np.cumsum(~y_sorted)
    precision = tps / np.maximum(tps + fps, 1)
    recall = tps / n_pos
    d_recall = np.diff(np.r_[0.0, recall])
    return float(np.sum(precision * d_recall))


def best_f1_threshold(y_true, score, n_grid: int = 101) -> tuple[float, float]:
    """Threshold maximising F1 on a uniform grid; returns ``(threshold, f1)``.

    Only ever applied to the VALIDATION split -- never to named benchmarks (leakage rule).
    """
    best_t, best_v = 0.5, -1.0
    for t in np.linspace(0.0, 1.0, n_grid):
        f1 = confusion(y_true, score, float(t))["f1"]
        if f1 > best_v:
            best_t, best_v = float(t), float(f1)
    return best_t, best_v


def regression_metrics(y_true, pred) -> dict:
    """MSE / MAE / max error / Pearson r for the Model B regression target."""
    t = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.asarray(pred, dtype=np.float64).ravel()
    err = p - t
    out = {
        "mse": float(np.mean(err**2)),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mae": float(np.mean(np.abs(err))),
        "max_abs_err": float(np.max(np.abs(err))) if err.size else 0.0,
        "mean_pred": float(np.mean(p)) if p.size else 0.0,
        "mean_target": float(np.mean(t)) if t.size else 0.0,
    }
    if t.size > 1 and np.std(t) > 0 and np.std(p) > 0:
        out["pearson_r"] = float(np.corrcoef(t, p)[0, 1])
    else:
        out["pearson_r"] = float("nan")
    return out


__all__ = [
    "average_precision",
    "best_f1_threshold",
    "confusion",
    "regression_metrics",
    "roc_auc",
    "roc_curve",
]
