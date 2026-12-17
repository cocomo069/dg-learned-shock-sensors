#!/usr/bin/env python3
"""
fig12_confusion.py: Figure 12 (training diagnostics).

In-distribution training evidence for both learned models, from the released
training runs (training/runs/modelA, modelB):

  (a) training and validation loss versus epoch, Model A (classifier);
  (b) Model A validation metrics versus epoch (ROC area, F1, false-positive
      rate), the in-distribution numbers of the training runs;
  (c) Model A validation confusion matrix at the deployment threshold;
  (d) training and validation loss versus epoch, Model B (regressor).

Data:
  training/runs/<model>/history.csv   per-epoch curve
  training/runs/<model>/metrics.json  final validation block
"""

from __future__ import annotations

import numpy as np

import style

CLR_TRAIN = style.OKABE_ITO["blue"]
CLR_VAL = style.OKABE_ITO["vermillion"]


@style.figure_main
def main():
    histA = style.load_history("A")
    metrA = style.load_training_metrics("A")
    histB = style.load_history("B")
    metrB = style.load_training_metrics("B")

    fig, axes = style.new_fig(w=style.W_SINGLE, h=style.W_SINGLE * 0.72,
                              nrows=2, ncols=2)
    (a, b), (c, d) = axes

    # ---- (a) Model A loss curves ----------------------------------------
    a.semilogy(histA["epoch"], histA["train_loss"], color=CLR_TRAIN,
               lw=1.2, label="training loss")
    a.semilogy(histA["epoch"], histA["val_loss"], color=CLR_VAL,
               lw=1.2, ls="--", label="validation loss")
    a.axvline(metrA["best_epoch"], color="0.6", lw=0.7, ls=":")
    a.set_xlabel("epoch (-)")
    a.set_ylabel("loss (-)")
    style.panel_title(a, "(a)  Model A (classifier) loss")
    a.legend(loc="upper right", fontsize=6.2, frameon=True, framealpha=1.0,
             facecolor="white", edgecolor="0.85")

    # ---- (b) Model A validation metrics vs epoch ------------------------
    b.plot(histA["epoch"], histA["val_roc_auc"], color=style.OKABE_ITO["green"],
           lw=1.2, label="ROC area")
    b.plot(histA["epoch"], histA["val_f1"], color=style.OKABE_ITO["purple"],
           lw=1.2, ls="-.", label="F1")
    b.plot(histA["epoch"], histA["val_fpr"], color=style.OKABE_ITO["sky"],
           lw=1.2, ls="--", label="false-positive rate")
    b.set_xlabel("epoch (-)")
    b.set_ylabel("validation metric (-)")
    b.set_ylim(-0.05, 1.1)
    style.panel_title(b, "(b)  Model A validation metrics")
    b.legend(loc="center right", fontsize=6.2, frameon=True, framealpha=1.0,
             facecolor="white", edgecolor="0.85")

    # ---- (c) Model A validation confusion matrix ------------------------
    v = metrA["val"]
    counts = np.array([[v["tn"], v["fp"]], [v["fn"], v["tp"]]], float)
    frac = counts / counts.sum()
    im = c.imshow(frac, cmap="Blues", vmin=0, vmax=frac.max())
    for i in range(2):
        for j in range(2):
            share = frac[i, j]
            c.text(j, i, f"{int(counts[i, j])}\n({100 * share:.1f}%)",
                   ha="center", va="center", fontsize=7.5,
                   color="white" if share > 0.5 * frac.max() else "0.15")
    c.set_xticks([0, 1], ["smooth", "troubled"])
    c.set_yticks([0, 1], ["smooth", "troubled"])
    c.set_xlabel("predicted class")
    c.set_ylabel("true class")
    c.grid(False)
    style.panel_title(c, f"(c)  Model A confusion, threshold {v['threshold']:g}")

    # ---- (d) Model B loss curves ----------------------------------------
    d.semilogy(histB["epoch"], histB["train_loss"], color=CLR_TRAIN,
               lw=1.2, label="training loss")
    d.semilogy(histB["epoch"], histB["val_loss"], color=CLR_VAL,
               lw=1.2, ls="--", label="validation loss")
    d.axvline(metrB["best_epoch"], color="0.6", lw=0.7, ls=":")
    d.set_xlabel("epoch (-)")
    d.set_ylabel("loss (-)")
    style.panel_title(d, "(d)  Model B (regressor) loss")
    d.legend(loc="upper right", fontsize=6.2, frameon=True, framealpha=1.0,
             facecolor="white", edgecolor="0.85")

    style.savefig(fig, "F12_training")


if __name__ == "__main__":
    main()
