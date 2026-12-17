#!/usr/bin/env python3
"""
fig13_sedov1d.py: Figure 13 (1D Sedov blast profiles).

The robustness section states that the Persson-Peraire viscosity route stalls
on the Sedov blast (giant diffusive-stability-limited steps, blast never
develops) while every blending method completes and converges.  This figure
makes that claim visual instead of textual:

  (a) density at the final time, degree N=5, finest mesh: the three blending
      methods against the 8000-cell MUSCL-Hancock reference, plus the M2
      profile frozen near its initial state;
  (b) L1(rho) versus resolution for the same four methods: blending converges
      under refinement, M2 stays at order one at every resolution.

Data:
  results.csv                          -> run_id, l1_rho per resolution
  raw/<run_id>/snapshot.h5             -> /x_cut, /rho_cut
  reference/exact/sedov_1d_8000_*.csv  -> x, rho reference
"""

from __future__ import annotations

import numpy as np

import style


BENCH = "sedov_1d"
WANT_DEGREE = 5
METHODS = ["hg_classical", "pp_visc", "hg_nn_class", "hg_nn_reg"]


@style.figure_main
def main():
    df = style.load_results(phase_hint="matrix_1d")
    sub = style.select(df, benchmark=BENCH)
    style.require(len(sub) > 0, "no Sedov-1D runs; run `--phase matrix_1d`")
    degree = style.preferred_degree(sub, WANT_DEGREE)

    fig, (a, b) = style.new_fig(w=style.W_SINGLE, h=style.W_SINGLE * 0.40,
                                nrows=1, ncols=2)

    # ---- (a) final density profiles -------------------------------------
    ref = style.load_reference_csv(BENCH)
    if ref is not None:
        a.plot(ref[0], ref[1], **style.REFERENCE_STYLE)
    for m in METHODS:
        if not len(style.select(df, benchmark=BENCH, method=m, degree=degree)):
            continue
        try:
            row = style.pick_one(df, f"{BENCH}/{m}", benchmark=BENCH,
                                 method=m, degree=degree)
            x, rho, _ = style.cut_profile(row["run_id"])
        except style.MissingData:
            continue
        a.plot(x, rho, **style.plot_kwargs(m, marker="", linewidth=1.2))
    a.set_xlabel(r"$x$ (m)")
    a.set_ylabel(r"$\rho$ (kg m$^{-3}$)")
    style.panel_title(a, f"(a)  density at final time, $N={degree}$")
    _h, _l = a.get_legend_handles_labels()
    style.top_legend(fig, _h, _l, ncol=min(len(_l), 3))

    # ---- (b) L1 vs resolution -------------------------------------------
    for m in METHODS:
        s = style.select(df, benchmark=BENCH, method=m, degree=degree)
        s = s.dropna(subset=["l1_rho", "cells"]).sort_values("cells")
        s = s[s["l1_rho"] > 0]
        if len(s) == 0:
            continue
        b.loglog(s["cells"], s["l1_rho"],
                 **style.plot_kwargs(m, linewidth=1.2))
    b.set_xlabel(r"requested cells (-)")
    b.set_ylabel(r"$L^1$ error in $\rho$ (-)")
    style.panel_title(b, "(b)  error vs resolution")

    style.savefig(fig, "F13_sedov1d")


if __name__ == "__main__":
    main()
