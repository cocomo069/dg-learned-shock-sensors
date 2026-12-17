#!/usr/bin/env python3
"""
fig05_vortex_convergence.py: Figure 5.

Isentropic vortex: a smooth flow with an exact solution.  Two things must hold
for a sensor to be admissible in smooth flow: it must not destroy the high-order
convergence rate, and it must not fire (the false-positive rate is the flagged
fraction, since the correct answer is zero everywhere).

Panels (2x2):
  (a) L2 density error vs degrees of freedom at a fixed degree, all methods,
      with a reference triangle for the expected order N+1;
  (b) false-positive rate vs DOF, all methods (log y, floored for display);
  (c) L2 error vs DOF for M1 vs M3 across degrees, training degrees {3,5}
      solid, held-out degrees dashed;
  (d) observed convergence order vs degree, M1 vs M3.

Data: results.csv (benchmark = isentropic_vortex).  Errors use the collocated
LGL quadrature (see experiments/README.md), so the observed order is clean.
"""

from __future__ import annotations

import numpy as np

import style


BENCH = "isentropic_vortex"
FIXED_DEGREE = 4
TRAIN_DEGREES = {3, 5}


@style.figure_main
def main():
    df = style.load_results(phase_hint="matrix_2d_cheap")
    vx = style.select(df, benchmark=BENCH)
    style.require(len(vx) > 0,
                  "no isentropic-vortex runs; run `--phase matrix_2d_cheap`")

    fig, axes = style.new_fig(w=style.W_SINGLE, h=style.W_SINGLE * 0.80,
                              nrows=2, ncols=2)
    (a, b), (c, d) = axes

    # ---- (a) L2 vs DOF at a fixed degree --------------------------------
    degree = style.preferred_degree(vx, FIXED_DEGREE)
    methods = style.methods_present(vx)
    for m in methods:
        sub = style.select(df, benchmark=BENCH, method=m, degree=degree)
        sub = sub.dropna(subset=["l2_rho", "dof"]).sort_values("dof")
        sub = sub[sub["l2_rho"] > 0]
        if len(sub) < 1:
            continue
        a.loglog(sub["dof"], sub["l2_rho"],
                 **style.plot_kwargs(m, linewidth=1.2))
    _order_triangle(a, degree + 1, dim=2)
    a.set_xlabel(r"degrees of freedom (-)")
    a.set_ylabel(r"$L^2$ error in $\rho$ (-)")
    style.panel_title(a, f"(a)  degree $N={degree}$")
    _h, _l = a.get_legend_handles_labels()
    style.top_legend(fig, _h, _l, ncol=len(_l))

    # ---- (b) false-positive rate vs DOF ---------------------------------
    floor = 1e-4
    for m in methods:
        sub = style.select(df, benchmark=BENCH, method=m, degree=degree)
        sub = sub.dropna(subset=["dof"]).sort_values("dof")
        fp = sub["false_positive_frac"].to_numpy(float)
        if np.all(np.isnan(fp)):
            fp = sub["flagged_frac"].to_numpy(float)
        fp = np.where(np.isfinite(fp), np.maximum(fp, floor), np.nan)
        if not np.any(np.isfinite(fp)):
            continue
        b.semilogy(sub["dof"], fp, **style.plot_kwargs(m, linewidth=1.2))
    b.axhline(floor, color="0.6", lw=0.6, ls=":")
    b.set_xscale("log")
    b.set_xlabel(r"degrees of freedom (-)")
    b.set_ylabel(r"false-positive rate (-)")
    b.set_ylim(top=4.0)          # headroom: the 100% M3 line hugs 1.0
    style.panel_title(b, "(b)  smooth flow")

    # ---- (c) degree sensitivity for M1 vs M3 ----------------------------
    for m in ("hg_classical", "hg_nn_class"):
        if m not in methods:
            continue
        degs = sorted(int(x) for x in
                      style.select(df, benchmark=BENCH, method=m)["degree"].dropna().unique())
        for N in degs:
            sub = style.select(df, benchmark=BENCH, method=m, degree=N)
            sub = sub.dropna(subset=["l2_rho", "dof"]).sort_values("dof")
            sub = sub[sub["l2_rho"] > 0]
            if len(sub) < 1:
                continue
            ls = "-" if N in TRAIN_DEGREES else "--"
            kw = style.plot_kwargs(m, linewidth=1.0, linestyle=ls, marker="")
            kw["label"] = None
            c.loglog(sub["dof"], sub["l2_rho"], **kw)
    c.set_xlabel(r"degrees of freedom (-)")
    c.set_ylabel(r"$L^2$ error in $\rho$ (-)")
    style.panel_title(c, "(c)  M1 vs M3, all $N$ (solid trained, dashed held-out)")
    # Coloured direct labels instead of a legend box: the data fills the
    # diagonal band and every corner hosts a curve, so any box would overlap.
    c.text(0.985, 0.965, "M3", transform=c.transAxes, ha="right", va="top",
           fontsize=7.5, fontweight="bold",
           color=style.mstyle("hg_nn_class").color)
    c.text(0.985, 0.875, "M1", transform=c.transAxes, ha="right", va="top",
           fontsize=7.5, fontweight="bold",
           color=style.mstyle("hg_classical").color)

    # ---- (d) observed order vs degree -----------------------------------
    for m in ("hg_classical", "hg_nn_class"):
        if m not in methods:
            continue
        Ns, orders = [], []
        for N in sorted(int(x) for x in
                        style.select(df, benchmark=BENCH, method=m)["degree"].dropna().unique()):
            sub = style.select(df, benchmark=BENCH, method=m, degree=N)
            sub = sub.dropna(subset=["l2_rho", "dof"]).sort_values("dof")
            sub = sub[sub["l2_rho"] > 0]
            if len(sub) < 2:
                continue
            _, p = style.observed_order(sub["dof"].to_numpy(),
                                        sub["l2_rho"].to_numpy(), dim=2)
            if len(p):
                Ns.append(N)
                orders.append(np.nanmean(p))
        if Ns:
            d.plot(Ns, orders, **style.plot_kwargs(m, linewidth=1.3))
    Nline = np.array(sorted(set(int(x) for x in vx["degree"].dropna().unique())))
    if Nline.size:
        d.plot(Nline, Nline + 1, color="0.5", ls=":", lw=0.8,
               label=r"$N+1$ (ideal)")
    d.axvspan(min(TRAIN_DEGREES) - 0.3, max(TRAIN_DEGREES) + 0.3,
              color="0.9", zorder=0)
    d.set_xlabel(r"polynomial degree $N$ (-)")
    d.set_ylabel(r"observed order (-)")
    style.panel_title(d, "(d)  observed order vs degree")
    # M1 climbs the diagonal and M3 hugs the bottom, so centre-right between
    # them is the one region no curve crosses.
    d.legend(loc="center right", fontsize=6.2, frameon=True,
             framealpha=1.0, facecolor="white", edgecolor="0.85")

    style.savefig(fig, "F05_vortex_convergence")


def _order_triangle(ax, order, dim=2, anchor=(0.62, 0.60), dx=0.28):
    """Draw a slope reference triangle for error ~ DOF^(-order/dim)."""
    x0, y0 = anchor
    x1 = x0 + dx
    slope = -order / dim
    y1 = y0 + slope * dx
    ax.plot([10 ** _ax_to_data(ax, x0, "x"), 10 ** _ax_to_data(ax, x1, "x")],
            [10 ** _ax_to_data(ax, y0, "y"), 10 ** _ax_to_data(ax, y1, "y")],
            transform=ax.transData, color="0.4", lw=0.9)
    ax.annotate(f"order {order}",
                xy=(0.5 * (x0 + x1), 0.5 * (y0 + y1) - 0.05),
                xycoords="axes fraction", fontsize=6.5, color="0.35",
                ha="center")


def _ax_to_data(ax, frac, which):
    """Map an axes-fraction position to a log10 data coordinate (rough guide)."""
    if which == "x":
        lo, hi = np.log10(ax.get_xlim())
    else:
        lo, hi = np.log10(ax.get_ylim())
    return lo + frac * (hi - lo)


if __name__ == "__main__":
    main()
