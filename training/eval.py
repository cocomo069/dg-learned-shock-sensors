"""Held-out evaluation of a trained indicator -- backend of the training-curve and confusion figure.

Given a TEST HDF5 ensemble (the named benchmarks, produced by the experiment driver) and a
trained network, this computes per-degree confusion matrices and ROC curves, and separates
IN-DISTRIBUTION degrees (those listed in the split manifest's ``train_degrees``, i.e. 3 and 5)
from OUT-OF-DISTRIBUTION degrees (everything else, i.e. 4, 6, 7).  Preregistered expectation:
performance degrades off the training degrees -- that degradation IS a result, not a bug.

LEAKAGE RULE (docs/preregistration.md): this script REPORTS, it never SELECTS.  No
threshold, architecture or checkpoint may be chosen using its output.  The decision threshold
comes from the training run's validation split (``metrics.json`` -> ``best_f1_threshold_on_val``)
or is simply fixed at 0.5.

Usage::

    python training/eval.py --data data/generated/benchmarks_1d.h5 \
        --splits data/splits/split_v1.json \
        --ckpt training/runs/modelA_.../best.pt \
        --out training/runs/modelA_.../eval_benchmarks.csv

    # or evaluate the exported JSON weights instead (verifies the deployed artefact):
    python training/eval.py --data ... --splits ... --weights .../weights.json --out ...

Outputs
-------
``--out``               summary CSV, one row per group (per degree, plus ``all``,
                        ``in_dist`` and ``ood`` aggregates)
``<out stem>_roc.csv``  ROC curve points per group (columns: group, degree, fpr, tpr,
                        threshold) -- direct input to figures/scripts/fig12_*.py

Python 3.13 compatible.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from dataset import EnsembleDataset, load_split_manifest  # noqa: E402
from export import forward_json  # noqa: E402
from metrics import (  # noqa: E402
    average_precision,
    confusion,
    regression_metrics,
    roc_auc,
    roc_curve,
)

SUMMARY_FIELDS = [
    "group",
    "degree",
    "in_distribution",
    "n",
    "n_pos",
    "n_neg",
    "pos_fraction",
    "threshold",
    "tp",
    "fp",
    "fn",
    "tn",
    "precision",
    "recall",
    "f1",
    "accuracy",
    "fpr",
    "balanced_accuracy",
    "roc_auc",
    "average_precision",
    "mean_score",
    "mse_vs_alpha_raw",
    "mae_vs_alpha_raw",
    "pearson_r_vs_alpha_raw",
    "n_runs",
    "n_boundary",
    "n_disagreement",
]


# --------------------------------------------------------------------------------------
def load_predictor(ckpt: str | None, weights: str | None, device: str = "cpu"):
    """Return ``(predict_fn, description)``.

    ``predict_fn(X: np.ndarray) -> np.ndarray`` maps (n, 10) features to (n,) scores in
    [0, 1].  Either a torch checkpoint or an exported JSON weight file may be given; the
    JSON path exercises exactly the artefact that ``src/mlp.jl`` loads.
    """
    if (ckpt is None) == (weights is None):
        raise ValueError("give exactly one of --ckpt or --weights")

    if weights is not None:
        with open(weights, "r", encoding="utf-8") as fh:
            w = json.load(fh)

        def predict(X):
            return np.asarray(forward_json(w, X)).ravel()

        return predict, f"json:{weights} (hash={w.get('feature_config_hash')})"

    import torch

    from export import load_checkpoint

    model, meta = load_checkpoint(ckpt)
    dev = torch.device(
        "cuda" if (device != "cpu" and torch.cuda.is_available()) else "cpu"
    )
    model = model.to(dev).eval()

    def predict(X):
        out = np.empty(X.shape[0], dtype=np.float64)
        step = 65536
        with torch.no_grad():
            for s in range(0, X.shape[0], step):
                xb = torch.from_numpy(np.ascontiguousarray(X[s : s + step])).to(dev)
                out[s : s + xb.shape[0]] = model(xb).float().cpu().numpy().ravel()
        return out

    cfg = meta.get("config", {})
    return predict, f"torch:{ckpt} (model {cfg.get('model')}, hidden {cfg.get('hidden')}, {dev})"


def threshold_from_metrics(metrics_path: str | None, default: float = 0.5) -> float:
    """Read the val-selected threshold from a training run's metrics.json, if given."""
    if not metrics_path:
        return default
    with open(metrics_path, "r", encoding="utf-8") as fh:
        m = json.load(fh)
    return float(m.get("val", {}).get("best_f1_threshold_on_val", default))


# --------------------------------------------------------------------------------------
def _row(
    group: str,
    degree,
    in_dist,
    y,
    score,
    alpha_raw,
    threshold: float,
    run_id,
    boundary,
    disagreement,
) -> dict:
    n = int(y.size)
    n_pos = int((y > 0.5).sum())
    cm = confusion(y, score, threshold)
    reg = regression_metrics(alpha_raw, score)
    return {
        "group": group,
        "degree": "" if degree is None else int(degree),
        "in_distribution": "" if in_dist is None else int(bool(in_dist)),
        "n": n,
        "n_pos": n_pos,
        "n_neg": n - n_pos,
        "pos_fraction": f"{(n_pos / n) if n else 0.0:.6f}",
        "threshold": f"{threshold:.4f}",
        "tp": cm["tp"],
        "fp": cm["fp"],
        "fn": cm["fn"],
        "tn": cm["tn"],
        "precision": f"{cm['precision']:.6f}",
        "recall": f"{cm['recall']:.6f}",
        "f1": f"{cm['f1']:.6f}",
        "accuracy": f"{cm['accuracy']:.6f}",
        "fpr": f"{cm['fpr']:.6f}",
        "balanced_accuracy": f"{cm['balanced_accuracy']:.6f}",
        "roc_auc": f"{roc_auc(y, score):.6f}",
        "average_precision": f"{average_precision(y, score):.6f}",
        "mean_score": f"{float(np.mean(score)) if n else 0.0:.6f}",
        "mse_vs_alpha_raw": f"{reg['mse']:.8g}",
        "mae_vs_alpha_raw": f"{reg['mae']:.8g}",
        "pearson_r_vs_alpha_raw": f"{reg['pearson_r']:.6f}",
        "n_runs": int(np.unique(run_id).size),
        "n_boundary": int((boundary == 1).sum()),
        "n_disagreement": int((disagreement == 1).sum()),
    }


def evaluate(
    data: str,
    splits: str,
    predict,
    out_csv: str,
    threshold: float = 0.5,
    split: str = "test",
    roc_csv: str | None = None,
    drop_boundary: bool = False,
    max_roc_points: int = 512,
) -> dict:
    """Score a held-out ensemble and write the summary + ROC CSVs."""
    manifest = load_split_manifest(splits)
    train_degrees = {int(d) for d in manifest.get("train_degrees", [])}

    ds = EnsembleDataset(
        h5_path=data,
        split_manifest=manifest,
        split=split,
        model="A",
        balance=False,          # never balance a held-out set
        subsample=None,
        drop_boundary=drop_boundary,
        restrict_degrees=False,  # evaluate every degree present, that is the point
        seed=0,
    )
    print(f"eval {ds.summary()}")

    score = np.asarray(predict(ds.features), dtype=np.float64).ravel()
    y = ds.labels
    alpha_raw = ds.alpha_raw
    degrees = ds.meta["degree"]
    run_id = ds.meta["run_id"]
    boundary = ds.meta["boundary"]
    disagreement = ds.label_disagreement

    rows: list[dict] = []
    roc_rows: list[dict] = []

    def add_group(name, mask, degree=None, in_dist=None):
        if not np.any(mask):
            return
        rows.append(
            _row(
                name,
                degree,
                in_dist,
                y[mask],
                score[mask],
                alpha_raw[mask],
                threshold,
                run_id[mask],
                boundary[mask],
                disagreement[mask],
            )
        )
        fpr, tpr, thr = roc_curve(y[mask], score[mask], max_points=max_roc_points)
        for f, t, h in zip(fpr, tpr, thr):
            roc_rows.append(
                {
                    "group": name,
                    "degree": "" if degree is None else int(degree),
                    "in_distribution": "" if in_dist is None else int(bool(in_dist)),
                    "fpr": f"{f:.8g}",
                    "tpr": f"{t:.8g}",
                    "threshold": ("inf" if not np.isfinite(h) else f"{h:.8g}"),
                }
            )

    add_group("all", np.ones(y.size, dtype=bool))

    in_mask = np.isin(degrees, list(train_degrees)) if train_degrees else np.zeros(y.size, bool)
    add_group("in_dist", in_mask, in_dist=True)
    add_group("ood", ~in_mask, in_dist=False)

    for d in sorted(int(v) for v in np.unique(degrees)):
        add_group(f"degree_{d}", degrees == d, degree=d, in_dist=d in train_degrees)

    # Hard-negative view: boundary elements and label-route disagreements.
    add_group("boundary_only", boundary == 1)
    add_group("interior_only", boundary == 0)
    add_group("label_agreement_only", disagreement == 0)

    os.makedirs(os.path.dirname(os.path.abspath(out_csv)) or ".", exist_ok=True)
    with open(out_csv, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=SUMMARY_FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out_csv}  ({len(rows)} groups)")

    if roc_csv is None:
        stem, _ = os.path.splitext(out_csv)
        roc_csv = stem + "_roc.csv"
    with open(roc_csv, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(
            fh, fieldnames=["group", "degree", "in_distribution", "fpr", "tpr", "threshold"]
        )
        w.writeheader()
        w.writerows(roc_rows)
    print(f"wrote {roc_csv}  ({len(roc_rows)} points)")

    for r in rows:
        if r["group"] in ("all", "in_dist", "ood"):
            print(
                f"  {r['group']:<10} n={r['n']:<8} auc={r['roc_auc']} "
                f"f1={r['f1']} precision={r['precision']} recall={r['recall']}"
            )
    return {"summary_csv": out_csv, "roc_csv": roc_csv, "rows": rows}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Held-out per-degree evaluation (in-distribution vs OOD) -- Fig 12 backend.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--data", required=True, help="held-out / benchmark HDF5 ensemble")
    ap.add_argument("--splits", required=True, help="split manifest (for train_degrees + run list)")
    ap.add_argument("--ckpt", default=None, help="torch checkpoint (best.pt)")
    ap.add_argument("--weights", default=None, help="exported JSON weights (weights.json)")
    ap.add_argument("--out", required=True, help="summary CSV path")
    ap.add_argument("--roc-out", dest="roc_out", default=None, help="ROC CSV path")
    ap.add_argument("--split", default="test", choices=("train", "val", "test"))
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument(
        "--threshold-from",
        dest="threshold_from",
        default=None,
        help="metrics.json of the training run; uses its VAL-selected best-F1 threshold",
    )
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda", "auto"))
    ap.add_argument("--drop-boundary", dest="drop_boundary", action="store_true")
    args = ap.parse_args(argv)

    predict, desc = load_predictor(args.ckpt, args.weights, device=args.device)
    print(f"predictor: {desc}")
    threshold = (
        threshold_from_metrics(args.threshold_from, args.threshold)
        if args.threshold_from
        else args.threshold
    )
    print(f"decision threshold: {threshold:.4f}")

    evaluate(
        data=args.data,
        splits=args.splits,
        predict=predict,
        out_csv=args.out,
        threshold=threshold,
        split=args.split,
        roc_csv=args.roc_out,
        drop_boundary=args.drop_boundary,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
