"""HDF5 ensemble -> in-RAM numpy/torch tensors, with leakage-safe run-level splitting.

INPUT CONTRACT (produced by the Julia data pipeline).  File
``data/generated/ensemble_{dim}d.h5``::

    /features            (n, 10)  float32   feature vector v1 (docs/features.md)
    /labels              (n,)     uint8     consensus label y (see docs/methods.md)
    /label_disagreement  (n,)     uint8     1 if the two label routes disagreed
    /alpha_raw           (n,)     float32   HG alpha, post alpha_min/alpha_max, PRE-smoothing
    /alpha_smooth        (n,)     float32   HG alpha after apply_smoothing!
    /hg_energy           (n,)     float32   HG modal energy E_e
    /meta/run_id         (n,)     int32
    /meta/family         (n,)     int8
    /meta/degree         (n,)     int8
    /meta/element        (n,)     int32
    /meta/time_index     (n,)     int16
    /meta/boundary       (n,)     uint8     1 if the element touches a domain boundary

Root attribute ``feature_config_hash == "lsc-features-v1"``.

SPLIT MANIFEST ``data/splits/split_v1.json``::

    {"train_runs": [...], "val_runs": [...], "train_degrees": [3, 5], ...}

THE SPLIT IS BY ``run_id``, NEVER BY ELEMENT.  Elements from adjacent time steps of the same
run are nearly identical, so an element-level split reports a meaningless ~99% accuracy.
``split_leaky_v1.json`` exists ONLY to demonstrate exactly that failure and
must never be used to select a model that goes into the main results.

Python 3.13 compatible.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

FEATURE_CONFIG_HASH = "lsc-features-v1"
N_FEATURES = 10

# Dataset keys read from the HDF5 file.
_META_KEYS = ("run_id", "family", "degree", "element", "time_index", "boundary")


# --------------------------------------------------------------------------------------
# Split manifest
# --------------------------------------------------------------------------------------
def load_split_manifest(path: str | os.PathLike) -> dict:
    """Read the JSON split manifest and normalise the run-id lists to numpy int arrays."""
    with open(path, "r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    if not isinstance(manifest, dict):
        raise ValueError(f"split manifest {path} must contain a JSON object")
    for key in ("train_runs", "val_runs"):
        if key not in manifest:
            raise KeyError(
                f"split manifest {path} is missing required key {key!r} "
                f"(present: {sorted(manifest)})"
            )
    return manifest


def runs_for_split(manifest: dict, split: str) -> np.ndarray:
    """Return the run-id array for ``split`` in {train, val, test}."""
    key = {"train": "train_runs", "val": "val_runs", "test": "test_runs"}.get(split)
    if key is None:
        raise ValueError(f"split must be one of train/val/test, got {split!r}")
    if key not in manifest:
        raise KeyError(
            f"split manifest has no {key!r} entry (available: {sorted(manifest)})"
        )
    return np.asarray(manifest[key], dtype=np.int64)


# --------------------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------------------
@dataclass
class EnsembleDataset:
    """Load one HDF5 ensemble, filter it to a split, and hold it in RAM as numpy float32.

    The generated datasets are < 5 GB, so everything is loaded eagerly; minibatching is done
    by index shuffling in ``train.py`` (much cheaper than a ``DataLoader`` for tiny MLPs).

    Parameters
    ----------
    h5_path : path to ``ensemble_{dim}d.h5``.
    split_manifest : path to ``split_v1.json`` (or an already-loaded dict).
    split : ``"train"``, ``"val"`` or ``"test"`` -- selects the run-id list.
    model : ``"A"`` (classification, target = labels) or ``"B"`` (regression, target =
        alpha_raw).  Class balancing is applied for Model A only.
    subsample : optional cap on the number of samples kept after filtering and BEFORE class
        balancing.  ``int`` = absolute count, ``float`` in (0, 1] = fraction.
    balance : Model A only -- undersample the negative class to ``pos_neg_ratio`` negatives
        per positive.
    pos_neg_ratio : negatives kept per positive when balancing (default 3.0 => 1:3).
    drop_boundary : if True, drop samples with ``meta/boundary == 1``.  DEFAULT IS FALSE
        (keep them): boundary elements are part of the deployed workload and feature v1
        replicates the element's own mean for missing neighbours.
    restrict_degrees : if True (default) keep only degrees listed in the manifest's
        ``train_degrees``.  Set False for held-out evaluation across degrees 3..7.
    degrees : explicit degree whitelist that overrides ``train_degrees``.
    drop_disagreement : if True, drop samples whose two label routes disagreed (see docs/methods.md).
        Default False -- the disagreement mask is reported, not silently discarded.
    seed : RNG seed; the dataset is fully deterministic given it.
    """

    h5_path: str | os.PathLike
    split_manifest: str | os.PathLike | dict
    split: str = "train"
    model: str = "A"
    subsample: int | float | None = None
    balance: bool = True
    pos_neg_ratio: float = 3.0
    drop_boundary: bool = False
    restrict_degrees: bool = True
    degrees: Sequence[int] | None = None
    drop_disagreement: bool = False
    seed: int = 0
    verify_hash: bool = True

    # Populated in __post_init__.
    features: np.ndarray = field(init=False, repr=False)
    labels: np.ndarray = field(init=False, repr=False)
    alpha_raw: np.ndarray = field(init=False, repr=False)
    alpha_smooth: np.ndarray = field(init=False, repr=False)
    hg_energy: np.ndarray = field(init=False, repr=False)
    label_disagreement: np.ndarray = field(init=False, repr=False)
    meta: dict = field(init=False, repr=False, default_factory=dict)
    stats: dict = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        if self.model not in ("A", "B"):
            raise ValueError(f"model must be 'A' or 'B', got {self.model!r}")
        manifest = (
            self.split_manifest
            if isinstance(self.split_manifest, dict)
            else load_split_manifest(self.split_manifest)
        )
        self._manifest = manifest

        raw = _read_h5(self.h5_path, verify_hash=self.verify_hash)
        n_total = raw["features"].shape[0]

        keep = np.ones(n_total, dtype=bool)

        # --- run-level split (NEVER element-level) ------------------------------------
        wanted_runs = runs_for_split(manifest, self.split)
        keep &= np.isin(raw["meta"]["run_id"].astype(np.int64), wanted_runs)
        n_after_runs = int(keep.sum())

        # --- degree filter -------------------------------------------------------------
        allowed_degrees = self._resolve_degrees(manifest)
        if allowed_degrees is not None:
            keep &= np.isin(
                raw["meta"]["degree"].astype(np.int64),
                np.asarray(allowed_degrees, dtype=np.int64),
            )
        n_after_degrees = int(keep.sum())

        # --- boundary / disagreement filters -------------------------------------------
        if self.drop_boundary:
            keep &= raw["meta"]["boundary"] == 0
        if self.drop_disagreement:
            keep &= raw["label_disagreement"] == 0
        idx = np.flatnonzero(keep)
        n_after_filters = idx.size

        if n_after_filters == 0:
            raise ValueError(
                f"split {self.split!r} of {self.h5_path} is empty after filtering "
                f"(runs kept {n_after_runs}, after degrees {n_after_degrees}). "
                f"Check that the manifest run ids match /meta/run_id."
            )

        rng = np.random.default_rng(self.seed)

        # --- subsample (before balancing, on the filtered pool) -------------------------
        n_before_subsample = idx.size
        idx = _apply_subsample(idx, self.subsample, rng)

        # --- class balancing (Model A only) --------------------------------------------
        y_all = raw["labels"]
        n_before_balance = idx.size
        balanced = False
        if self.model == "A" and self.balance:
            idx, balanced = _balance_indices(idx, y_all, self.pos_neg_ratio, rng)

        idx = np.sort(idx)  # stable, cache-friendly ordering; shuffling happens per epoch

        self.features = np.ascontiguousarray(raw["features"][idx], dtype=np.float32)
        self.labels = raw["labels"][idx].astype(np.float32)
        self.alpha_raw = raw["alpha_raw"][idx].astype(np.float32)
        self.alpha_smooth = raw["alpha_smooth"][idx].astype(np.float32)
        self.hg_energy = raw["hg_energy"][idx].astype(np.float32)
        self.label_disagreement = raw["label_disagreement"][idx].astype(np.uint8)
        self.meta = {k: raw["meta"][k][idx] for k in _META_KEYS}

        n_pos = int((self.labels > 0.5).sum())
        n_neg = int(self.labels.size - n_pos)
        self.stats = {
            "h5_path": str(self.h5_path),
            "split": self.split,
            "model": self.model,
            "n_total_in_file": int(n_total),
            "n_after_run_filter": n_after_runs,
            "n_after_degree_filter": n_after_degrees,
            "n_after_all_filters": int(n_after_filters),
            "n_before_subsample": int(n_before_subsample),
            "n_before_balance": int(n_before_balance),
            "n_samples": int(self.labels.size),
            "n_pos": n_pos,
            "n_neg": n_neg,
            "pos_fraction": (n_pos / self.labels.size) if self.labels.size else 0.0,
            "balanced": bool(balanced),
            "pos_neg_ratio_target": float(self.pos_neg_ratio),
            "degrees": sorted(int(d) for d in np.unique(self.meta["degree"])),
            "n_runs": int(np.unique(self.meta["run_id"]).size),
            "n_boundary": int((self.meta["boundary"] == 1).sum()),
            "n_disagreement": int((self.label_disagreement == 1).sum()),
            "drop_boundary": bool(self.drop_boundary),
            "drop_disagreement": bool(self.drop_disagreement),
            "seed": int(self.seed),
        }

    # ----------------------------------------------------------------------------------
    def _resolve_degrees(self, manifest: dict) -> list[int] | None:
        if self.degrees is not None:
            return [int(d) for d in self.degrees]
        if not self.restrict_degrees:
            return None
        train_degrees = manifest.get("train_degrees")
        if train_degrees is None:
            return None
        return [int(d) for d in train_degrees]

    # ----------------------------------------------------------------------------------
    def __len__(self) -> int:
        return int(self.labels.size)

    def __getitem__(self, i):
        return self.features[i], self.target[i]

    @property
    def target(self) -> np.ndarray:
        """Training target: labels for Model A, HG raw alpha for Model B."""
        return self.labels if self.model == "A" else self.alpha_raw

    @property
    def n_features(self) -> int:
        return int(self.features.shape[1])

    def pos_weight(self, cap: float = 20.0) -> float:
        """w+ = n_neg / n_pos, capped (class-weighted BCE)."""
        n_pos = int((self.labels > 0.5).sum())
        n_neg = int(self.labels.size - n_pos)
        if n_pos == 0:
            return float(cap)
        return float(min(cap, n_neg / n_pos))

    def tensors(self, device: str | None = None):
        """Return ``(X, t)`` as torch float32 tensors; ``t`` has shape (n, 1)."""
        import torch

        X = torch.from_numpy(self.features)
        t = torch.from_numpy(np.ascontiguousarray(self.target)).reshape(-1, 1)
        if device is not None:
            X = X.to(device)
            t = t.to(device)
        return X, t

    def nbytes(self) -> int:
        return int(
            self.features.nbytes
            + self.labels.nbytes
            + self.alpha_raw.nbytes
            + self.alpha_smooth.nbytes
            + self.hg_energy.nbytes
        )

    def summary(self) -> str:
        s = self.stats
        return (
            f"[{s['split']}] n={s['n_samples']} "
            f"(pos={s['n_pos']}, neg={s['n_neg']}, pos_frac={s['pos_fraction']:.4f}) "
            f"runs={s['n_runs']} degrees={s['degrees']} "
            f"balanced={s['balanced']} boundary_kept={not s['drop_boundary']}"
        )


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def _read_h5(path: str | os.PathLike, verify_hash: bool = True) -> dict:
    import h5py

    path = os.fspath(path)
    if not os.path.exists(path):
        raise FileNotFoundError(f"HDF5 ensemble not found: {path}")

    with h5py.File(path, "r") as fh:
        if verify_hash:
            got = fh.attrs.get("feature_config_hash")
            if isinstance(got, bytes):
                got = got.decode("utf-8")
            if got is None:
                raise ValueError(
                    f"{path} has no root attribute 'feature_config_hash'; refusing to "
                    f"train on an unversioned feature set (docs/features.md)."
                )
            if str(got) != FEATURE_CONFIG_HASH:
                raise ValueError(
                    f"{path} feature_config_hash={got!r} but this training code implements "
                    f"{FEATURE_CONFIG_HASH!r}. Regenerate the data or bump the feature spec."
                )

        features = np.asarray(fh["/features"][()], dtype=np.float32)
        if features.ndim != 2 or features.shape[1] != N_FEATURES:
            raise ValueError(
                f"{path}: /features has shape {features.shape}, expected (n, {N_FEATURES})"
            )
        n = features.shape[0]

        def _get(name: str, dtype, default=None):
            if name in fh:
                arr = np.asarray(fh[name][()])
                if arr.shape[0] != n:
                    raise ValueError(
                        f"{path}: {name} has length {arr.shape[0]}, expected {n}"
                    )
                return arr.astype(dtype)
            if default is None:
                raise KeyError(f"{path}: required dataset {name} is missing")
            return np.full(n, default, dtype=dtype)

        out = {
            "features": features,
            "labels": _get("/labels", np.float32),
            "label_disagreement": _get("/label_disagreement", np.uint8, 0),
            "alpha_raw": _get("/alpha_raw", np.float32),
            "alpha_smooth": _get("/alpha_smooth", np.float32, 0.0),
            "hg_energy": _get("/hg_energy", np.float32, 0.0),
            "meta": {
                "run_id": _get("/meta/run_id", np.int64),
                "family": _get("/meta/family", np.int64, 0),
                "degree": _get("/meta/degree", np.int64),
                "element": _get("/meta/element", np.int64, 0),
                "time_index": _get("/meta/time_index", np.int64, 0),
                "boundary": _get("/meta/boundary", np.uint8, 0),
            },
        }

    if not np.all(np.isfinite(out["features"])):
        bad = int((~np.isfinite(out["features"])).sum())
        raise ValueError(f"{path}: /features contains {bad} non-finite entries")
    return out


def _apply_subsample(
    idx: np.ndarray, subsample: int | float | None, rng: np.random.Generator
) -> np.ndarray:
    if subsample is None:
        return idx
    if isinstance(subsample, float) and 0.0 < subsample <= 1.0:
        n_keep = int(round(subsample * idx.size))
    else:
        n_keep = int(subsample)
    if n_keep <= 0:
        raise ValueError(f"subsample={subsample!r} keeps zero samples")
    if n_keep >= idx.size:
        return idx
    return rng.choice(idx, size=n_keep, replace=False)


def _balance_indices(
    idx: np.ndarray,
    labels: np.ndarray,
    pos_neg_ratio: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, bool]:
    """Undersample negatives to ``pos_neg_ratio`` negatives per positive.

    Positives are never dropped (they are the minority class and the expensive signal).
    Returns ``(indices, did_balance)``.
    """
    if pos_neg_ratio <= 0:
        raise ValueError("pos_neg_ratio must be > 0")
    y = labels[idx] > 0.5
    pos = idx[y]
    neg = idx[~y]
    if pos.size == 0 or neg.size == 0:
        return idx, False
    n_neg_target = int(round(pos_neg_ratio * pos.size))
    if n_neg_target >= neg.size:
        return idx, False
    neg = rng.choice(neg, size=n_neg_target, replace=False)
    return np.concatenate([pos, neg]), True


def make_datasets(
    h5_path,
    split_manifest,
    model: str = "A",
    subsample: int | float | None = None,
    balance: bool = True,
    pos_neg_ratio: float = 3.0,
    drop_boundary: bool = False,
    restrict_degrees: bool = True,
    seed: int = 0,
    splits: Iterable[str] = ("train", "val"),
) -> dict:
    """Convenience: build several splits from one manifest with identical options.

    Validation is NEVER class-balanced -- val loss and val precision/recall must be measured
    on the natural class distribution, otherwise early stopping optimises a fiction.
    """
    out = {}
    for split in splits:
        out[split] = EnsembleDataset(
            h5_path=h5_path,
            split_manifest=split_manifest,
            split=split,
            model=model,
            subsample=subsample if split == "train" else None,
            balance=balance and split == "train",
            pos_neg_ratio=pos_neg_ratio,
            drop_boundary=drop_boundary,
            restrict_degrees=restrict_degrees,
            seed=seed,
        )
    return out


__all__ = [
    "EnsembleDataset",
    "FEATURE_CONFIG_HASH",
    "N_FEATURES",
    "load_split_manifest",
    "make_datasets",
    "runs_for_split",
]
