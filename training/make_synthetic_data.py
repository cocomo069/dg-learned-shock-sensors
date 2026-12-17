"""Synthetic HDF5 ensemble that mimics the data contract -- SMOKE TESTING ONLY.

This file exists so that training/ can be exercised end to end before the Julia data
pipeline produces real ensembles.  It is NOT training data: the features are
Gaussian noise and the labels come from a planted linear rule plus label noise.  Nothing
produced from it may be reported as a result.

It writes exactly the contract consumed by training/dataset.py::

    /features (n,10) f32, /labels (n,) u8, /label_disagreement (n,) u8,
    /alpha_raw (n,) f32, /alpha_smooth (n,) f32, /hg_energy (n,) f32,
    /meta/{run_id i32, family i8, degree i8, element i32, time_index i16, boundary u8}
    root attr feature_config_hash = "lsc-features-v1"

plus a matching run-level split manifest.

Usage::

    python training/make_synthetic_data.py --n 50000 --out training/_smoke/ensemble_1d.h5 \
        --splits training/_smoke/split_v1.json --seed 0

Python 3.13 compatible.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

FEATURE_CONFIG_HASH = "lsc-features-v1"
N_FEATURES = 10

# Planted rule on features f1..f10 (see docs/features.md for what each slot means).
# f1/f2 = top modal energy fractions, f3 = spectral decay slope, f7 = neighbour jump,
# f8 = second difference, f9 = nodal range -- the ones a real modal sensor keys on.
PLANTED_W = np.array([2.2, 1.4, -1.1, -0.3, 0.0, 0.0, 1.9, 1.2, 1.5, 0.4], dtype=np.float64)
PLANTED_B = -3.4  # makes positives a minority, like real troubled-element data


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def make(
    n: int = 50_000,
    n_runs: int = 40,
    seed: int = 0,
    degrees: tuple[int, ...] = (3, 5),
    ood_degrees: tuple[int, ...] = (4, 6, 7),
    ood_run_fraction: float = 0.25,
    boundary_fraction: float = 0.02,
    label_noise: float = 0.03,
) -> dict:
    """Build all arrays of the contract.  Deterministic given ``seed``."""
    rng = np.random.default_rng(seed)

    # ---- run-level metadata (the split is by run, so runs come first) -----------------
    run_ids = np.arange(1, n_runs + 1, dtype=np.int64)
    n_ood_runs = max(1, int(round(ood_run_fraction * n_runs)))
    ood_runs = set(rng.choice(run_ids, size=n_ood_runs, replace=False).tolist())
    run_degree = {}
    run_family = {}
    for r in run_ids:
        pool = ood_degrees if int(r) in ood_runs else degrees
        run_degree[int(r)] = int(rng.choice(pool))
        run_family[int(r)] = int(rng.integers(0, 4))  # 0 Riemann 1 smooth 2 tanh 3 contact

    # ---- assign samples to runs -------------------------------------------------------
    sample_run = rng.choice(run_ids, size=n, replace=True)
    degree = np.array([run_degree[int(r)] for r in sample_run], dtype=np.int64)
    family = np.array([run_family[int(r)] for r in sample_run], dtype=np.int64)
    element = rng.integers(0, 200, size=n).astype(np.int64)
    time_index = rng.integers(0, 100, size=n).astype(np.int64)
    boundary = (rng.random(n) < boundary_fraction).astype(np.uint8)

    # ---- features ---------------------------------------------------------------------
    X = rng.normal(0.0, 1.0, size=(n, N_FEATURES))
    # f10 is a deterministic function of the degree: (N - 3) / 4 for N in 3..7.
    X[:, 9] = (degree - 3.0) / 4.0
    # Smooth-family runs get damped high-frequency indicators (hard negatives).
    smooth = family == 1
    X[smooth, 0] *= 0.35
    X[smooth, 1] *= 0.35
    X[smooth, 6] *= 0.40

    logits = X @ PLANTED_W + PLANTED_B
    p_true = _sigmoid(logits)
    labels = (rng.random(n) < p_true).astype(np.uint8)
    # Label noise + a disagreement bit that correlates with the ambiguous band.
    flip = rng.random(n) < label_noise
    labels[flip] = 1 - labels[flip]
    ambiguous = np.abs(logits) < 0.75
    label_disagreement = ((ambiguous & (rng.random(n) < 0.5)) | flip).astype(np.uint8)

    # ---- HG-like alpha ----------------------------------------------------------------
    alpha_raw = np.clip(0.5 * _sigmoid(1.8 * logits), 0.0, 0.5)
    alpha_raw[alpha_raw < 0.001] = 0.0  # alpha_min zeroing (see docs/methods.md)
    # "smoothing" stand-in: pull each value toward a run-local mean.
    alpha_smooth = np.empty_like(alpha_raw)
    for r in run_ids:
        m = sample_run == r
        if np.any(m):
            alpha_smooth[m] = np.maximum(alpha_raw[m], 0.5 * float(alpha_raw[m].mean()))
    hg_energy = np.clip(_sigmoid(logits) * rng.uniform(0.5, 1.5, size=n), 0.0, 1.0)

    return {
        "features": X.astype(np.float32),
        "labels": labels,
        "label_disagreement": label_disagreement,
        "alpha_raw": alpha_raw.astype(np.float32),
        "alpha_smooth": alpha_smooth.astype(np.float32),
        "hg_energy": hg_energy.astype(np.float32),
        "meta": {
            "run_id": sample_run.astype(np.int32),
            "family": family.astype(np.int8),
            "degree": degree.astype(np.int8),
            "element": element.astype(np.int32),
            "time_index": time_index.astype(np.int16),
            "boundary": boundary,
        },
        "_run_degree": run_degree,
        "_run_ids": run_ids,
    }


def write_h5(data: dict, path: str) -> str:
    import h5py

    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with h5py.File(path, "w") as fh:
        fh.attrs["feature_config_hash"] = FEATURE_CONFIG_HASH
        fh.attrs["synthetic"] = 1
        fh.attrs["note"] = "SYNTHETIC smoke-test data -- not for any reported result"
        fh.create_dataset("features", data=data["features"], compression="gzip")
        for key in ("labels", "label_disagreement", "alpha_raw", "alpha_smooth", "hg_energy"):
            fh.create_dataset(key, data=data[key], compression="gzip")
        g = fh.create_group("meta")
        for key, arr in data["meta"].items():
            g.create_dataset(key, data=arr, compression="gzip")
    return path


def write_splits(data: dict, path: str, seed: int = 0, train_degrees=(3, 5)) -> str:
    """Run-level manifest: 70% of in-distribution runs train, 30% val; OOD degrees test."""
    rng = np.random.default_rng(seed + 991)
    run_degree = data["_run_degree"]
    train_degrees = tuple(int(d) for d in train_degrees)
    in_dist = np.asarray(sorted(r for r, d in run_degree.items() if d in train_degrees))
    out_dist = sorted(r for r, d in run_degree.items() if d not in train_degrees)
    perm = rng.permutation(in_dist.size)
    n_train = max(1, int(round(0.7 * in_dist.size)))
    train_runs = sorted(int(r) for r in in_dist[perm[:n_train]])
    val_runs = sorted(int(r) for r in in_dist[perm[n_train:]])
    manifest = {
        "version": "smoke-v1",
        "note": "SYNTHETIC smoke-test split; the real manifest is data/splits/split_v1.json",
        "split_by": "run_id",
        "train_runs": train_runs,
        "val_runs": val_runs,
        "test_runs": [int(r) for r in out_dist],
        "train_degrees": list(train_degrees),
        "test_degrees": sorted({int(run_degree[r]) for r in out_dist}) or [4, 6, 7],
    }
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(manifest, fh, indent=2)
        fh.write("\n")
    return path


def main(argv: list[str] | None = None) -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description="Generate synthetic smoke-test ensemble data.")
    ap.add_argument("--n", type=int, default=50_000)
    ap.add_argument("--runs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(here, "_smoke", "ensemble_1d.h5"))
    ap.add_argument("--splits", default=os.path.join(here, "_smoke", "split_v1.json"))
    args = ap.parse_args(argv)

    data = make(n=args.n, n_runs=args.runs, seed=args.seed)
    h5 = write_h5(data, args.out)
    sp = write_splits(data, args.splits, seed=args.seed)
    pos = int(data["labels"].sum())
    print(f"wrote {h5}  ({args.n} samples, {pos} positive = {pos / args.n:.3%})")
    print(f"wrote {sp}")
    with open(sp, "r", encoding="utf-8") as fh:
        m = json.load(fh)
    print(
        f"  train_runs={len(m['train_runs'])} val_runs={len(m['val_runs'])} "
        f"test_runs={len(m['test_runs'])} train_degrees={m['train_degrees']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
