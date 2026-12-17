#!/usr/bin/env python3
"""
fig02_sod.py: Figure 2.

Sod shock tube density profiles, all six methods at a fixed degree, against the
exact Riemann solution.  Four panels (2x2, <=2 per row):

  (a) full-domain density, every method plus the exact solution;
  (b) zoom on the contact discontinuity (the smearing test);
  (c) zoom on the shock front (over/undershoot test);
  (d) pointwise absolute density error vs the exact solution (log scale).

Data (per method, finest mesh at the chosen degree):
  results.csv                       -> run_id
  raw/<run_id>/snapshot.h5          -> /x_cut, /rho_cut, /rho_ref_cut
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

import style


BENCH = "sod"
WANT_DEGREE = 5


def _collect(df, degree):
    """{method: (x, rho, rho_ref)} for every method with a usable snapshot."""
    out = {}
    ref = None
    for m in style.methods_present(style.select(df, benchmark=BENCH, degree=degree)):
        try:
            row = style.pick_one(df, f"{BENCH}/{m}", benchmark=BENCH,
                                 method=m, degree=degree)
            x, rho, rr = style.cut_profile(row["run_id"])
        except style.MissingData:
            continue
        out[m] = (x, rho)
        if rr is not None and ref is None:
            ref = (x, rr)
    return out, ref


@style.figure_main
def main():
    df = style.load_results(phase_hint="matrix_1d")
    sod = style.select(df, benchmark=BENCH)
    style.require(len(sod) > 0,
                  "no completed Sod runs; run `--phase baselines` or "
                  "`--phase matrix_1d` first")
    degree = style.preferred_degree(sod, WANT_DEGREE)

    profiles, ref = _collect(df, degree)
    style.require(profiles, f"no Sod snapshots at degree {degree}; rerun that row")

    fig, axes = style.new_fig(w=style.W_SINGLE, h=style.W_SINGLE * 0.74,
                              nrows=2, ncols=2)
    (a, b), (c, d) = axes

    # ---- (a) full domain -------------------------------------------------
    if ref is not None:
        a.plot(ref[0], ref[1], **style.REFERENCE_STYLE)
    for m, (x, rho) in profiles.items():
        a.plot(x, rho, **style.plot_kwargs(m, marker="", linewidth=1.2))
    a.set_xlabel(r"$x$ (m)")
    a.set_ylabel(r"$\rho$ (kg m$^{-3}$)")
    style.panel_title(a, "(a)  density")
    _h, _l = a.get_legend_handles_labels()
    style.top_legend(fig, _h, _l, ncol=len(_l))

    # ---- (b) contact zoom, (c) shock zoom -------------------------------
    # Contact ~ x in [0.60, 0.75]; shock ~ x in [0.80, 0.92] at t = 0.2.
    _zoom(b, profiles, ref, (0.58, 0.76), "(b)  contact")
    _zoom(c, profiles, ref, (0.80, 0.92), "(c)  shock front")

    # ---- (d) pointwise error --------------------------------------------
    # Raw |rho - rho_exact| oscillates over ~14 decades point to point and
    # four raw traces bury each other; plot the rolling-maximum ENVELOPE so
    # the per-method error level and the discontinuity spikes stay readable.
    if ref is not None:
        xr, rr = ref
        for m, (x, rho) in profiles.items():
            ri = np.interp(x, xr, rr)
            err = np.abs(rho - ri)
            err = np.where(err <= 0, np.nan, err)
            env = _rolling_max(err, w=25)
            d.semilogy(x, env, **style.plot_kwargs(m, marker="",
                                                   linewidth=1.1))
        d.set_ylabel(r"$|\rho - \rho_{\mathrm{exact}}|$ envelope (kg m$^{-3}$)")
    else:
        d.text(0.5, 0.5, "no exact reference available",
               transform=d.transAxes, ha="center", va="center", fontsize=8)
    d.set_xlabel(r"$x$ (m)")
    style.panel_title(d, "(d)  pointwise error (rolling max)")

    fig.suptitle("")  # never a suptitle 
    style.savefig(fig, "F02_sod")


def _rolling_max(y, w=25):
    """NaN-aware rolling maximum (envelope) with window w."""
    y = np.asarray(y, float)
    out = np.full_like(y, np.nan)
    h = w // 2
    for i in range(y.size):
        seg = y[max(0, i - h):i + h + 1]
        if np.any(np.isfinite(seg)):
            out[i] = np.nanmax(seg)
    return out


def _zoom(ax, profiles, ref, xr, label):
    lo, hi = xr
    if ref is not None:
        xrf, rrf = ref
        msk = (xrf >= lo) & (xrf <= hi)
        ax.plot(xrf[msk], rrf[msk], **style.REFERENCE_STYLE)
    for m, (x, rho) in profiles.items():
        msk = (x >= lo) & (x <= hi)
        ax.plot(x[msk], rho[msk],
                **style.plot_kwargs(m, marker="", linewidth=1.1))
    ax.set_xlim(lo, hi)
    ax.set_xlabel(r"$x$ (m)")
    ax.set_ylabel(r"$\rho$ (kg m$^{-3}$)")
    style.panel_title(ax, label)


if __name__ == "__main__":
    main()
