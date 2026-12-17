#!/usr/bin/env python3
"""
fig06_sedov_contours.py: Figure 6.

Sedov blast wave in 2D: an extreme-strength radial shock and a positivity
stress test.  A clean circular shock with no carbuncle or grid imprint is the
pass criterion.

Layout (2x2, at most two panels per row):
  (a)-(c) filled density fields for the three completing blending methods
          (M1 classical, M3 classifier, M4 regression) on a SHARED colour
          scale with one colorbar, thin white contour lines overlaid so the
          shock-front circularity is readable;
  (d)     azimuthally averaged radial density profile of the same three
          fields, overlaid: quantitative agreement, not just visual.

M2 (Persson-Peraire viscosity) is omitted: it does not complete the
near-vacuum blast (see README), so it has no meaningful field to draw.

Data (per method):
  results.csv                    -> run_id (finest mesh at the chosen degree)
  raw/<run_id>/snapshot.h5       -> /u, /node_coordinates  (2D)
"""

from __future__ import annotations

import numpy as np

import style


BENCH = "sedov_2d"
PANEL_METHODS = ["hg_classical", "hg_nn_class", "hg_nn_reg"]


def _radial_profile(snap, nbins=48):
    xyz = snap["xyz"]
    x, y = xyz[0].ravel(), xyz[1].ravel()
    rho = style.element_field(snap, "rho").ravel()
    r = np.hypot(x, y)
    edges = np.linspace(0.0, np.nanmax(r), nbins + 1)
    mid = 0.5 * (edges[1:] + edges[:-1])
    prof = np.full(nbins, np.nan)
    for k in range(nbins):
        sel = (r >= edges[k]) & (r < edges[k + 1])
        if np.any(sel):
            prof[k] = np.nanmean(rho[sel])
    return mid, prof


@style.figure_main
def main():
    df = style.load_results(phase_hint="matrix_2d_cheap")
    style.require(len(style.select(df, benchmark=BENCH)) > 0,
                  "no Sedov-2D runs; run `--phase matrix_2d_cheap`")

    degree, snaps = style.collect_finite_snapshots(df, BENCH, PANEL_METHODS)
    style.require(snaps, "no finite Sedov-2D snapshots; run `--phase matrix_2d_cheap`")
    methods = [m for m in PANEL_METHODS if m in snaps]

    vmin = min(np.nanmin(style.element_field(s, "rho")) for s in snaps.values())
    vmax = max(np.nanmax(style.element_field(s, "rho")) for s in snaps.values())

    fig, axes = style.new_fig(w=style.W_SINGLE, h=style.W_SINGLE * 0.88,
                              nrows=2, ncols=2)
    axflat = [axes[0, 0], axes[0, 1], axes[1, 0]]
    prof_ax = axes[1, 1]
    labels = ["(a)", "(b)", "(c)"]

    pc = None
    for ax, m, lab in zip(axflat, methods, labels):
        pc = style.plot_field_2d(ax, snaps[m], var="rho", cmap="viridis",
                                 vmin=vmin, vmax=vmax)
        # A few thin light contours so shock circularity is readable on top
        # of the colour field.
        try:
            style.contour_field_2d(ax, snaps[m], var="rho", levels=8,
                                   colors="white", linewidths=0.3, alpha=0.85)
        except style.MissingData:
            pass
        ax.set_xlabel(r"$x$ (m)")
        ax.set_ylabel(r"$y$ (m)")
        style.panel_label(ax, f"{lab}  {style.mstyle(m).tag}", color="white",
                          bbox=dict(boxstyle="round,pad=0.15", fc="black",
                                    ec="none", alpha=0.45))
    for ax in axflat[len(methods):]:
        ax.axis("off")

    if pc is not None:
        cb = fig.colorbar(pc, ax=axflat[:len(methods)], shrink=0.85,
                          location="right", pad=0.02)
        cb.set_label(r"$\rho$ (kg m$^{-3}$)")

    # ---- (d) radial profiles --------------------------------------------
    for m in methods:
        mid, prof = _radial_profile(snaps[m])
        prof_ax.plot(mid, prof, **style.plot_kwargs(m, marker="",
                                                    linewidth=1.3))
    prof_ax.set_xlabel(r"$r$ (m)")
    prof_ax.set_ylabel(r"azimuthal mean $\rho$ (kg m$^{-3}$)")
    style.panel_title(prof_ax, "(d)  radial profile")
    # The blast interior is evacuated and the shock ring sits mid-radius, so
    # the upper-right corner above the decaying tail stays clear.
    prof_ax.legend(loc="upper right", fontsize=6.0, frameon=True,
                   framealpha=1.0, facecolor="white", edgecolor="0.85")

    style.savefig(fig, "F06_sedov_contours")


if __name__ == "__main__":
    main()
