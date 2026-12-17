"""Train Model A (classifier) or Model B (regressor) for the learned shock indicator.

Losses
-----------------------
Model A -- class-weighted binary cross-entropy, since troubled elements are a small
minority::

    L = -(1/M) sum_e [ w+ * y_e log p_e + w- * (1 - y_e) log(1 - p_e) ],
    w+ = min(n_neg / n_pos, 20),   w- = 1

    Implemented with BCEWithLogitsLoss(pos_weight=w+) on the pre-sigmoid logits
    (model[:-1](x)); mathematically identical, numerically stable.

Model B -- MSE against the recorded HG raw alpha plus a sparsity penalty that discourages
activation in smooth regions::

    L = (1/M) sum_e (alpha_hat_e - alpha_e_ref)^2 + (lambda/M) sum_e alpha_hat_e,
    lambda = 1e-3

Usage
-----
    python training/train.py --model A \
        --data data/generated/ensemble_1d.h5 \
        --splits data/splits/split_v1.json \
        --hidden 32,32 --act tanh --lr 1e-3 --epochs 200 --batch 8192 --seed 0 \
        --out training/runs/modelA_1d_h32

Outputs in ``--out``: ``best.pt``, ``weights.json`` (frozen schema, via export.py),
``metrics.json``, ``history.csv``, ``config.json``.

LEAKAGE RULE: ``--splits`` must point at the run-level manifest.  Model selection happens on
the validation ensembles only; named benchmarks are evaluated once, afterwards, with
``eval.py``.  ``split_leaky_v1.json`` exists ONLY for the leakage demonstration.

Python 3.13 compatible.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import sys
import time

import numpy as np
import torch
import torch.nn as nn

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from dataset import EnsembleDataset  # noqa: E402
from export import export_model, forward_json  # noqa: E402
from metrics import best_f1_threshold, confusion, regression_metrics, roc_auc  # noqa: E402
from models import (  # noqa: E402
    FEATURE_CONFIG_HASH,
    HPARAM_GRID,
    build_mlp,
    check_in_grid,
    count_parameters,
    describe,
    model_config,
    parse_hidden,
    seed_everything,
)

POS_WEIGHT_CAP = 20.0  # cap the class weight so w+ cannot explode
DEFAULT_LAMBDA_SPARSITY = 1e-3  # see docs/features.md
GPU_RESIDENT_LIMIT_BYTES = 512 * 1024**2  # keep whole dataset on device below this size


# --------------------------------------------------------------------------------------
def pick_device(requested: str = "auto") -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested but torch.cuda.is_available() is False")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def device_report(device: torch.device) -> dict:
    info = {
        "device": str(device),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "python": platform.python_version(),
    }
    if device.type == "cuda":
        idx = device.index or 0
        props = torch.cuda.get_device_properties(idx)
        info["gpu_name"] = torch.cuda.get_device_name(idx)
        info["gpu_capability"] = f"sm_{props.major}{props.minor}"
        info["gpu_total_mem_gb"] = round(props.total_memory / 1024**3, 2)
    return info


def print_device(device: torch.device) -> dict:
    info = device_report(device)
    if device.type == "cuda":
        print(
            f"device: cuda -- {info['gpu_name']} ({info['gpu_capability']}, "
            f"{info['gpu_total_mem_gb']} GB), torch {info['torch_version']} "
            f"cu{str(info['torch_cuda_version']).replace('.', '')}"
        )
        if info["gpu_capability"] in ("sm_60", "sm_61", "sm_62"):
            print(
                "note: Pascal (sm_61) may emit a deprecation warning from torch -- harmless; "
                "cu118 still ships Pascal kernels (Pascal GPUs)."
            )
    else:
        print(f"device: cpu, torch {info['torch_version']} (cuda_available=False)")
    return info


# --------------------------------------------------------------------------------------
class Trainer:
    def __init__(self, args):
        self.args = args
        self.hidden = parse_hidden(args.hidden)
        seed_everything(args.seed)

        self.device = pick_device(args.device)
        self.device_info = print_device(self.device)

        if not check_in_grid(self.hidden, args.act, args.lr):
            print(
                "WARNING: (hidden={}, act={}, lr={}) is OUTSIDE the preregistered grid "
                "{}. Fine for smoke tests; results reported for the study must come from "
                "inside the grid (docs/preregistration.md).".format(
                    self.hidden, args.act, args.lr, HPARAM_GRID
                )
            )

        # ---- data --------------------------------------------------------------------
        common = dict(
            h5_path=args.data,
            split_manifest=args.splits,
            model=args.model,
            pos_neg_ratio=args.pos_neg_ratio,
            drop_boundary=args.drop_boundary,
            restrict_degrees=not args.all_degrees,
            seed=args.seed,
        )
        self.train_ds = EnsembleDataset(
            split="train",
            subsample=args.subsample,
            balance=(args.model == "A") and not args.no_balance,
            **common,
        )
        # Validation is NEVER balanced: early stopping must see the natural class ratio.
        self.val_ds = EnsembleDataset(split="val", subsample=None, balance=False, **common)
        print("train " + self.train_ds.summary())
        print("val   " + self.val_ds.summary())

        # ---- model -------------------------------------------------------------------
        self.model = build_mlp(
            n_in=self.train_ds.n_features,
            hidden=self.hidden,
            act=args.act,
            head="sigmoid",
        ).to(self.device)
        print(f"model {args.model}: {describe(self.model)}")

        # ---- tensors -----------------------------------------------------------------
        total_bytes = self.train_ds.nbytes() + self.val_ds.nbytes()
        self.data_device = (
            self.device
            if (self.device.type == "cuda" and total_bytes < GPU_RESIDENT_LIMIT_BYTES)
            else torch.device("cpu")
        )
        self.Xtr, self.ttr = self.train_ds.tensors(self.data_device)
        self.Xva, self.tva = self.val_ds.tensors(self.data_device)
        if self.data_device != self.device:
            print(
                f"dataset ({total_bytes / 1024**2:.1f} MB) staged on CPU; batches copied "
                f"to {self.device} each step"
            )

        # ---- loss --------------------------------------------------------------------
        if args.model == "A":
            self.pos_weight_value = self.train_ds.pos_weight(cap=POS_WEIGHT_CAP)
            print(
                f"class weight w+ = min(n_neg/n_pos, {POS_WEIGHT_CAP:g}) "
                f"= {self.pos_weight_value:.4f}"
            )
            self.bce = nn.BCEWithLogitsLoss(
                pos_weight=torch.tensor([self.pos_weight_value], device=self.device)
            )
        else:
            self.pos_weight_value = float("nan")
            self.lambda_sparsity = float(args.lambda_sparsity)
            print(f"sparsity penalty lambda = {self.lambda_sparsity:g}")

        # ---- optimiser ---------------------------------------------------------------
        self.opt = torch.optim.AdamW(
            self.model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
        if args.sched == "cosine":
            self.sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.opt, T_max=max(1, args.epochs), eta_min=args.lr * 0.01
            )
        elif args.sched == "plateau":
            self.sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.opt, mode="min", factor=0.5, patience=max(1, args.patience // 3)
            )
        else:
            self.sched = None

        self.gen = torch.Generator(device="cpu").manual_seed(args.seed)
        self.history: list[dict] = []

    # ----------------------------------------------------------------------------------
    def _logits(self, x: torch.Tensor) -> torch.Tensor:
        """Pre-sigmoid output (the head is the last module of the Sequential)."""
        return self.model[:-1](x)

    def _loss_A(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.bce(self._logits(x), t)

    def _loss_B(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        pred = self.model(x)
        return torch.mean((pred - t) ** 2) + self.lambda_sparsity * torch.mean(pred)

    def loss(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self._loss_A(x, t) if self.args.model == "A" else self._loss_B(x, t)

    # ----------------------------------------------------------------------------------
    def train_epoch(self) -> float:
        self.model.train()
        n = self.Xtr.shape[0]
        perm = torch.randperm(n, generator=self.gen)
        if self.data_device.type == "cuda":
            perm = perm.to(self.data_device)
        total, seen = 0.0, 0
        for start in range(0, n, self.args.batch):
            idx = perm[start : start + self.args.batch]
            xb = self.Xtr[idx]
            tb = self.ttr[idx]
            if self.data_device != self.device:
                xb = xb.to(self.device, non_blocking=True)
                tb = tb.to(self.device, non_blocking=True)
            self.opt.zero_grad(set_to_none=True)
            loss = self.loss(xb, tb)
            loss.backward()
            if self.args.grad_clip > 0:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.args.grad_clip)
            self.opt.step()
            bs = idx.numel()
            total += float(loss.detach()) * bs
            seen += bs
        return total / max(seen, 1)

    @torch.no_grad()
    def evaluate(self, X: torch.Tensor, t: torch.Tensor) -> tuple[float, np.ndarray]:
        """Return ``(mean loss, predictions in [0,1] as numpy)``, batched to bound memory."""
        self.model.eval()
        n = X.shape[0]
        total, seen = 0.0, 0
        preds = np.empty(n, dtype=np.float64)
        step = max(self.args.batch, 8192)
        for start in range(0, n, step):
            xb = X[start : start + step]
            tb = t[start : start + step]
            if self.data_device != self.device:
                xb = xb.to(self.device, non_blocking=True)
                tb = tb.to(self.device, non_blocking=True)
            loss = self.loss(xb, tb)
            total += float(loss) * xb.shape[0]
            seen += xb.shape[0]
            preds[start : start + xb.shape[0]] = (
                self.model(xb).detach().float().cpu().numpy().ravel()
            )
        return total / max(seen, 1), preds

    # ----------------------------------------------------------------------------------
    def fit(self) -> dict:
        args = self.args
        os.makedirs(args.out, exist_ok=True)
        hist_path = os.path.join(args.out, "history.csv")

        if args.model == "A":
            fields = [
                "epoch", "lr", "train_loss", "val_loss",
                "val_precision", "val_recall", "val_f1", "val_roc_auc",
                "val_accuracy", "val_fpr", "seconds",
            ]
        else:
            fields = [
                "epoch", "lr", "train_loss", "val_loss",
                "val_mse", "val_mae", "val_pearson_r", "val_mean_pred", "seconds",
            ]

        best_loss = math.inf
        best_epoch = -1
        best_state = None
        bad_epochs = 0
        y_val = self.val_ds.labels
        t_val = self.val_ds.target
        t0 = time.time()

        with open(hist_path, "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()

            for epoch in range(1, args.epochs + 1):
                e0 = time.time()
                train_loss = self.train_epoch()
                val_loss, val_pred = self.evaluate(self.Xva, self.tva)
                lr_now = self.opt.param_groups[0]["lr"]

                row = {
                    "epoch": epoch,
                    "lr": f"{lr_now:.8g}",
                    "train_loss": f"{train_loss:.8g}",
                    "val_loss": f"{val_loss:.8g}",
                    "seconds": f"{time.time() - e0:.3f}",
                }
                if args.model == "A":
                    cm = confusion(y_val, val_pred, 0.5)
                    row.update(
                        val_precision=f"{cm['precision']:.6f}",
                        val_recall=f"{cm['recall']:.6f}",
                        val_f1=f"{cm['f1']:.6f}",
                        val_roc_auc=f"{roc_auc(y_val, val_pred):.6f}",
                        val_accuracy=f"{cm['accuracy']:.6f}",
                        val_fpr=f"{cm['fpr']:.6f}",
                    )
                else:
                    rm = regression_metrics(t_val, val_pred)
                    row.update(
                        val_mse=f"{rm['mse']:.8g}",
                        val_mae=f"{rm['mae']:.8g}",
                        val_pearson_r=f"{rm['pearson_r']:.6f}",
                        val_mean_pred=f"{rm['mean_pred']:.6f}",
                    )
                writer.writerow(row)
                fh.flush()
                self.history.append(row)

                if self.sched is not None:
                    if args.sched == "plateau":
                        self.sched.step(val_loss)
                    else:
                        self.sched.step()

                improved = val_loss < best_loss - args.min_delta
                if improved:
                    best_loss = val_loss
                    best_epoch = epoch
                    best_state = {
                        k: v.detach().clone() for k, v in self.model.state_dict().items()
                    }
                    bad_epochs = 0
                else:
                    bad_epochs += 1

                if epoch % args.log_every == 0 or epoch == 1 or improved:
                    extra = (
                        f" f1={row.get('val_f1', '-')} auc={row.get('val_roc_auc', '-')}"
                        if args.model == "A"
                        else f" mae={row.get('val_mae', '-')}"
                    )
                    print(
                        f"epoch {epoch:4d}/{args.epochs}  train {train_loss:.6f}  "
                        f"val {val_loss:.6f}{extra}"
                        + ("  *" if improved else "")
                    )

                if bad_epochs >= args.patience:
                    print(
                        f"early stopping at epoch {epoch} "
                        f"(no val improvement for {args.patience} epochs)"
                    )
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        wall = time.time() - t0
        print(f"best val loss {best_loss:.6f} at epoch {best_epoch}  ({wall:.1f} s)")

        return self._finalise(best_loss, best_epoch, wall)

    # ----------------------------------------------------------------------------------
    def _finalise(self, best_loss: float, best_epoch: int, wall: float) -> dict:
        args = self.args
        cfg = model_config(
            self.train_ds.n_features, self.hidden, args.act, "sigmoid", args.model
        )

        ckpt_path = os.path.join(args.out, "best.pt")
        torch.save(
            {
                "state_dict": {
                    k: v.detach().cpu() for k, v in self.model.state_dict().items()
                },
                "config": cfg,
                "epoch": best_epoch,
                "val_loss": float(best_loss),
                "args": vars(args),
            },
            ckpt_path,
        )
        print(f"wrote {ckpt_path}")

        # Final validation pass with the restored best weights.
        val_loss, val_pred = self.evaluate(self.Xva, self.tva)
        y_val = self.val_ds.labels
        t_val = self.val_ds.target

        metrics = {
            "model": args.model,
            "feature_config_hash": FEATURE_CONFIG_HASH,
            "best_epoch": best_epoch,
            "best_val_loss": float(best_loss),
            "final_val_loss": float(val_loss),
            "wall_seconds": float(wall),
            "n_parameters": count_parameters(self.model),
            "hyperparameters": {
                "hidden": list(self.hidden),
                "act": args.act,
                "lr": args.lr,
                "batch": args.batch,
                "epochs_requested": args.epochs,
                "weight_decay": args.weight_decay,
                "sched": args.sched,
                "patience": args.patience,
                "seed": args.seed,
                "in_preregistered_grid": check_in_grid(self.hidden, args.act, args.lr),
            },
            "device": self.device_info,
            "train_stats": self.train_ds.stats,
            "val_stats": self.val_ds.stats,
        }

        if args.model == "A":
            metrics["pos_weight"] = self.pos_weight_value
            cm = confusion(y_val, val_pred, 0.5)
            best_t, best_f1 = best_f1_threshold(y_val, val_pred)
            metrics["val"] = {
                **cm,
                "roc_auc": roc_auc(y_val, val_pred),
                "best_f1_threshold_on_val": best_t,
                "best_f1_on_val": best_f1,
            }
        else:
            metrics["lambda_sparsity"] = self.lambda_sparsity
            metrics["val"] = regression_metrics(t_val, val_pred)
            # Model B is also usable as a detector: score = alpha_hat.
            metrics["val"]["roc_auc_vs_label"] = roc_auc(y_val, val_pred)

        with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8", newline="\n") as fh:
            json.dump(metrics, fh, indent=2, sort_keys=False)
            fh.write("\n")
        with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8", newline="\n") as fh:
            json.dump({"model_config": cfg, "args": vars(args)}, fh, indent=2)
            fh.write("\n")

        # ---- automatic export into the FROZEN JSON schema ----------------------------
        weights_path = os.path.join(args.out, "weights.json")
        cpu_model = self.model.to("cpu")
        export_model(cpu_model, weights_path, feature_config_hash=FEATURE_CONFIG_HASH)
        with open(weights_path, "r", encoding="utf-8") as fh:
            weights = json.load(fh)
        rng = np.random.default_rng(0)
        probe = rng.normal(size=(16, self.train_ds.n_features))
        with torch.no_grad():
            torch_out = (
                cpu_model.to(torch.float64)(torch.from_numpy(probe)).numpy().ravel()
            )
        json_out = np.asarray(forward_json(weights, probe)).ravel()
        err = float(np.max(np.abs(torch_out - json_out)))
        print(f"wrote {weights_path}  (export round-trip max |diff| = {err:.3e})")
        if err > 1e-10:
            raise RuntimeError(f"export round-trip failed: max |diff| = {err:.3e}")
        metrics["export_roundtrip_max_abs_diff"] = err
        with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8", newline="\n") as fh:
            json.dump(metrics, fh, indent=2, sort_keys=False)
            fh.write("\n")

        return metrics


# --------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Train the learned shock indicator (Model A classifier / Model B regressor).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--model", choices=("A", "B"), required=True)
    ap.add_argument("--data", required=True, help="path to ensemble_{dim}d.h5")
    ap.add_argument("--splits", required=True, help="path to split_v1.json (RUN-level split)")
    ap.add_argument("--hidden", default="32,32", help="comma-separated hidden widths")
    ap.add_argument("--act", default="tanh", choices=("tanh", "relu"))
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="output dir (default training/runs/<auto>)")

    ap.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    ap.add_argument("--sched", default="cosine", choices=("cosine", "plateau", "none"))
    ap.add_argument("--patience", type=int, default=20, help="early-stopping patience (epochs)")
    ap.add_argument("--min-delta", dest="min_delta", type=float, default=0.0)
    ap.add_argument("--weight-decay", dest="weight_decay", type=float, default=1e-4)
    ap.add_argument("--grad-clip", dest="grad_clip", type=float, default=0.0)
    ap.add_argument(
        "--lambda-sparsity",
        dest="lambda_sparsity",
        type=float,
        default=DEFAULT_LAMBDA_SPARSITY,
        help="Model B sparsity penalty weight",
    )
    ap.add_argument("--subsample", type=float, default=None, help="cap on training samples")
    ap.add_argument("--pos-neg-ratio", dest="pos_neg_ratio", type=float, default=3.0)
    ap.add_argument("--no-balance", dest="no_balance", action="store_true")
    ap.add_argument("--drop-boundary", dest="drop_boundary", action="store_true")
    ap.add_argument(
        "--all-degrees",
        dest="all_degrees",
        action="store_true",
        help="ignore manifest train_degrees (NOT for the main results)",
    )
    ap.add_argument("--log-every", dest="log_every", type=int, default=10)
    return ap


def normalise_args(args):
    if args.subsample is not None:
        args.subsample = (
            args.subsample if 0.0 < args.subsample <= 1.0 else int(args.subsample)
        )
    if args.out is None:
        h = "x".join(str(x) for x in parse_hidden(args.hidden))
        stem = os.path.splitext(os.path.basename(args.data))[0]
        args.out = os.path.join(
            _HERE, "runs", f"model{args.model}_{stem}_{h}_{args.act}_lr{args.lr:g}_s{args.seed}"
        )
    return args


def main(argv: list[str] | None = None) -> int:
    args = normalise_args(build_parser().parse_args(argv))
    os.makedirs(args.out, exist_ok=True)
    print(f"out: {args.out}")
    trainer = Trainer(args)
    trainer.fit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
