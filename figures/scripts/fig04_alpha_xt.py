#!/usr/bin/env python3
"""
fig04_alpha_xt.py: Figure 4.

Blending coefficient alpha in space and time on Shu-Osher, classical versus
learned.  The story: the classical and regression indicators fire only along
the shock trajectory, while the classifier adds a persistent low-amplitude
background over the smooth regions.

The background is orders of magnitude below the alpha_max cap, so the maps use
a LOGARITHMIC colour scale (LogNorm): on a linear 0..0.5 scale both the shock
band and the haze are invisible (the panel renders nearly solid dark, a defect
found by page-render QA).  Values below the 1e-3 floor draw in a dark
under-colour, so "off" reads as dark and any triggering is visible.

Panels (2x2, shared log colour scale on a-c):
  (a) alpha(x, t), M1 classical modal indicator;
  (b) alpha(x, t), M3 learned classifier;
  (c) alpha(x, t), M4 learned regression;
  (d) time-averaged alpha(x) on a log axis, raw per-element trace (faint) plus
      a rolling mean (solid), so the M3 background level is quantitative.

Data (per method, finest mesh at the chosen degree):
  results.csv                    -> run_id
  raw/<run_id>/alpha_history.h5  -> /t, /alpha (nt, nelem), /x_centroids
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

import style


BENCH = "shu_osher"
WANT_DEGREE = 5
PANEL_METHODS = ["hg_classical", "hg_nn_class", "hg_nn_reg"]
ALPHA_FLOOR = 1e-3          # log-scale floor; below this draws as "off" (dark)
MEAN_FLOOR = 1e-6           # display floor for the time-mean panel


def _load(df, method, degree):
    row = style.pick_one(df, f"{BENCH}/{method}", benchmark=BENCH,
                         method=method, degree=degree)
    t, a, xc = style.load_alpha(row["run_id"])
    return t, a, xc


def _rolling_mean(y, w=15):
    if y.size < w:
        return y
    kernel = np.ones(w) / w
    return np.convolve(y, kernel, mode="same")


@style.figure_main
def main():
    df = style.load_results(phase_hint="matrix_1d")
    so = style.select(df, benchmark=BENCH)
    style.require(len(so) > 0, "no Shu-Osher runs; run `--phase matrix_1d`")
    degree = style.preferred_degree(so, WANT_DEGREE)

    maps = {}
    for m in PANEL_METHODS:
        if not len(style.select(df, benchmark=BENCH, method=m, degree=degree)):
            continue
        try:
            maps[m] = _load(df, m, degree)
        except style.MissingData:
            continue
    style.require(maps, "alpha_history.h5 missing for every method; the "
                        "AlphaRecorderCallback did not run")

    vmax = max(np.nanmax(a) for _, a, _ in maps.values())
    vmax = max(vmax, 2 * ALPHA_FLOOR)
    norm = LogNorm(vmin=ALPHA_FLOOR, vmax=vmax)
    # Zero alpha is masked "bad" under LogNorm and sub-floor alpha is "under";
    # both must draw in the same dark off-colour or the M1/M4 panels (mostly
    # exact zeros) render white while the M3 panel (tiny positives) renders
    # dark, which misreads as a data difference.
    cmap = plt.get_cmap("magma").with_extremes(under="#14041c", bad="#14041c")

    fig, axes = style.new_fig(w=style.W_SINGLE, h=style.W_SINGLE * 0.78,
                              nrows=2, ncols=2)
    (a1, a2), (a3, a4) = axes
    panel_axes = {"hg_classical": a1, "hg_nn_class": a2, "hg_nn_reg": a3}
    titles = {"hg_classical": "(a)  M1 classical",
              "hg_nn_class": "(b)  M3 learned classifier",
              "hg_nn_reg": "(c)  M4 learned regression"}

    pcm = None
    for m in PANEL_METHODS:
        ax = panel_axes[m]
        if m not in maps:
            ax.text(0.5, 0.5, "not available", transform=ax.transAxes,
                    ha="center", va="center", fontsize=8)
            ax.set_xticks([]); ax.set_yticks([])
            continue
        t, a, xc = maps[m]
        order = np.argsort(xc)
        X, T = np.meshgrid(xc[order], t)
        pcm = ax.pcolormesh(X, T, a[:, order], cmap=cmap, norm=norm,
                            shading="auto", rasterized=True)
        ax.set_ylabel(r"$t$ (s)")
        ax.set_xlabel(r"$x$ (m)")
        ax.grid(False)
        style.panel_title(ax, titles[m])

    if pcm is not None:
        cb = fig.colorbar(pcm, ax=[a1, a2, a3], shrink=0.85,
                          location="right", pad=0.02, extend="min")
        cb.set_label(r"blending $\alpha$ (-), log scale")

    # ---- (d) time-averaged alpha(x), log axis ---------------------------
    for m in PANEL_METHODS:
        if m not in maps:
            continue
        t, a, xc = maps[m]
        order = np.argsort(xc)
        abar = np.nanmean(a, axis=0)[order]
        # Rolling mean only: the raw per-element trace oscillates between the
        # floor and ~1e-3 element to element and renders as a solid noise
        # band, burying the three curves the panel is meant to compare.
        a4.semilogy(xc[order],
                    np.maximum(_rolling_mean(abar), MEAN_FLOOR),
                    **style.plot_kwargs(m, marker="", linewidth=1.4))
    a4.set_ylim(MEAN_FLOOR * 0.7, 0.05)
    a4.set_xlabel(r"$x$ (m)")
    a4.set_ylabel(r"time-mean $\alpha$ (-)")
    style.panel_title(a4, "(d)  time-averaged (rolling mean)")
    # M1/M4 hug the display floor away from the shock and M3 sits mid-plot,
    # so the upper-right corner is clear of every curve.
    a4.legend(loc="upper right", fontsize=6.0, framealpha=0.95, borderpad=0.4)

    style.savefig(fig, "F04_alpha_xt")


if __name__ == "__main__":
    main()
