#!/usr/bin/env python3
"""
fig07_riemann2d_schlieren.py: Figure 7.

Two-dimensional Riemann problem (configuration 3): four interacting shocks and
contact discontinuities rolling up into a central jet.  Numerical Schlieren
(exp(-k|grad rho|/max|grad rho|)) for four methods on the finest mesh, the
standard way to expose small-scale structure and any sensor-induced smearing.

Data (per method):
  results.csv                    -> run_id (finest mesh at the chosen degree)
  raw/<run_id>/snapshot.h5       -> /u, /node_coordinates  (2D)
"""

from __future__ import annotations

import style


BENCH = "riemann2d_cfg3"
# The four core methods that carry a valid field here (IDP fails the 2D-Riemann
# boundary condition; the neural-viscosity variant M5 is untrained). We only draw
# panels whose snapshot is finite, at a degree that has clean data (the N=5 runs
# blow up on this case, so collect_finite_snapshots falls back to N=3).
CANDIDATE_METHODS = ["hg_classical", "pp_visc", "hg_nn_class", "hg_nn_reg"]


@style.figure_main
def main():
    df = style.load_results(phase_hint="matrix_2d_cheap")
    style.require(len(style.select(df, benchmark=BENCH)) > 0,
                  "no 2D-Riemann runs; run `--phase matrix_2d_cheap`")

    degree, snaps = style.collect_finite_snapshots(df, BENCH, CANDIDATE_METHODS)
    style.require(snaps, "no finite 2D-Riemann snapshots; run `--phase matrix_2d_cheap`")

    methods = [m for m in CANDIDATE_METHODS if m in snaps]
    nrows, ncols = style.grid_for(len(methods))
    fig, axes = style.new_fig(w=style.W_SINGLE,
                              h=style.W_SINGLE * (0.5 if nrows == 1 else 0.94),
                              nrows=nrows, ncols=ncols, squeeze=False)
    axflat = axes.ravel()
    labels = [f"({c})" for c in "abcdef"]

    for ax, m, lab in zip(axflat, methods, labels):
        style.plot_field_2d(ax, snaps[m], var="schlieren", cmap="Greys_r")
        ax.set_xlabel(r"$x$ (m)")
        ax.set_ylabel(r"$y$ (m)")
        style.panel_label(ax, f"{lab}  {style.mstyle(m).tag}",
                          color="white",
                          bbox=dict(boxstyle="round,pad=0.15", fc="black",
                                    ec="none", alpha=0.45))
    for ax in axflat[len(methods):]:      # hide any unused cell
        ax.axis("off")

    style.savefig(fig, "F07_riemann2d_schlieren")


if __name__ == "__main__":
    main()
