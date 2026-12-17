#!/usr/bin/env python3
"""
fig03_shu_osher.py: Figure 3.

Shu-Osher problem: a Mach-3 shock running into a sinusoidal density field.  The
smooth high-frequency structure behind the shock is the false-positive trap for
a shock sensor.  Two panels:

  (a) full-domain density, all methods against the fine reference;
  (b) zoom on the post-shock oscillatory region, where an over-eager indicator
      smears the entropy waves.

Data (per method, finest mesh at the chosen degree):
  results.csv                      -> run_id
  raw/<run_id>/snapshot.h5         -> /x_cut, /rho_cut, /rho_ref_cut
"""

from __future__ import annotations

import numpy as np

import style


BENCH = "shu_osher"
WANT_DEGREE = 5
ZOOM = (0.4, 2.6)          # the oscillatory region on the [-5, 5] domain


@style.figure_main
def main():
    df = style.load_results(phase_hint="matrix_1d")
    so = style.select(df, benchmark=BENCH)
    style.require(len(so) > 0,
                  "no completed Shu-Osher runs; run `--phase matrix_1d` first")
    degree = style.preferred_degree(so, WANT_DEGREE)

    profiles, ref = {}, None
    for m in style.methods_present(style.select(df, benchmark=BENCH, degree=degree)):
        try:
            row = style.pick_one(df, f"{BENCH}/{m}", benchmark=BENCH,
                                 method=m, degree=degree)
            x, rho, rr = style.cut_profile(row["run_id"])
        except style.MissingData:
            continue
        profiles[m] = (x, rho)
        if rr is not None and ref is None:
            ref = (x, rr)
    style.require(profiles, f"no Shu-Osher snapshots at degree {degree}")

    fig, (a, b) = style.new_fig(w=style.W_SINGLE, h=style.W_SINGLE * 0.42,
                                ncols=2)

    if ref is not None:
        a.plot(ref[0], ref[1], **style.REFERENCE_STYLE)
    for m, (x, rho) in profiles.items():
        a.plot(x, rho, **style.plot_kwargs(m, marker="", linewidth=1.0))
    a.axvspan(ZOOM[0], ZOOM[1], color="0.85", alpha=0.5, zorder=0)
    a.set_xlabel(r"$x$ (m)")
    a.set_ylabel(r"$\rho$ (kg m$^{-3}$)")
    _h, _l = a.get_legend_handles_labels()
    style.top_legend(fig, _h, _l, ncol=len(_l))
    style.panel_title(a, "(a)  density vs WENO5 reference")

    if ref is not None:
        xrf, rrf = ref
        msk = (xrf >= ZOOM[0]) & (xrf <= ZOOM[1])
        b.plot(xrf[msk], rrf[msk], **style.REFERENCE_STYLE)
    for m, (x, rho) in profiles.items():
        msk = (x >= ZOOM[0]) & (x <= ZOOM[1])
        b.plot(x[msk], rho[msk],
               **style.plot_kwargs(m, marker="", linewidth=1.1))
    b.set_xlim(*ZOOM)
    b.set_xlabel(r"$x$ (m)")
    b.set_ylabel(r"$\rho$ (kg m$^{-3}$)")
    style.panel_title(b, "(b)  oscillatory zoom")

    style.savefig(fig, "F03_shu_osher")


if __name__ == "__main__":
    main()
