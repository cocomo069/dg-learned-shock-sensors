#!/usr/bin/env python3
"""
fig11_pareto.py: Figure 11.

Accuracy against cost, and how the learned sensors behave off their training
range.  Panels (2x2):

  (a) L2 error vs wall-clock on the isentropic vortex (the accuracy case), one
      marker per (method, mesh, degree); the lower-left envelope is the Pareto
      front;
  (b) L1 error vs wall-clock on Sod (the shock case);
  (c) error vs polynomial degree on the vortex, M1 vs M3 vs M4, with the
      training degrees {3,5} shaded, the test of whether the learned sensor
      degrades outside the range it was trained on;
  (d) indicator overhead: per-evaluation indicator time as a fraction of
      wall-clock per step, by method.

Data: results.csv only.
"""

from __future__ import annotations

import numpy as np

import style


TRAIN_DEGREES = {3, 5}


@style.figure_main
def main():
    df = style.load_results(phase_hint="matrix")

    fig, axes = style.new_fig(w=style.W_SINGLE, h=style.W_SINGLE * 0.80,
                              nrows=2, ncols=2)
    (a, b), (c, d) = axes

    _pareto(df, a, "isentropic_vortex", "l2_rho",
            r"$L^2$ error in $\rho$ (-)", "(a)  isentropic vortex")
    _pareto(df, b, "sod", "l1_rho",
            r"$L^1$ error in $\rho$ (-)", "(b)  Sod shock tube")
    _degree_sensitivity(df, c)
    _overhead(df, d)

    style.savefig(fig, "F11_pareto")


def _pareto(df, ax, bench, ycol, ylabel, label):
    sub = style.select(df, benchmark=bench).dropna(subset=[ycol, "walltime_s"])
    sub = sub[(sub[ycol] > 0) & (sub["walltime_s"] > 0)]
    style.require(len(sub) > 0, f"no cost/accuracy data for {bench}")
    for m in style.methods_present(sub):
        s = sub[sub["method"] == m]
        mk = style.mstyle(m)
        ax.scatter(s["walltime_s"], s[ycol], s=16, marker=mk.marker,
                   facecolor=mk.color, edgecolor="0.2", linewidth=0.3,
                   label=mk.tag, zorder=3)
    # Pareto front over all points (minimise both).
    pts = sub[["walltime_s", ycol]].to_numpy(float)
    front = _pareto_front(pts)
    if len(front) > 1:
        front = front[np.argsort(front[:, 0])]
        ax.plot(front[:, 0], front[:, 1], color="0.35", lw=0.9, ls="--",
                zorder=2, label="Pareto front")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"wall-clock (s)")
    ax.set_ylabel(ylabel)
    style.panel_title(ax, label)
    # Points cluster in the upper band and the Pareto front descends, so the
    # lower-left (fast + accurate, the dominated-empty corner) is clear. Opaque
    # frame so nothing shows through.
    ax.legend(loc="lower left", fontsize=5.6, ncol=1, frameon=True,
              framealpha=0.9, edgecolor="0.85", borderpad=0.3,
              handletextpad=0.4, labelspacing=0.25)


def _pareto_front(pts):
    order = np.argsort(pts[:, 0])
    best = np.inf
    keep = []
    for i in order:
        if pts[i, 1] <= best:
            best = pts[i, 1]
            keep.append(pts[i])
    return np.array(keep) if keep else pts


def _degree_sensitivity(df, ax):
    bench = "isentropic_vortex"
    sub = style.select(df, benchmark=bench)
    style.require(len(sub) > 0, "no vortex runs for the degree study")
    for m in ("hg_classical", "hg_nn_class", "hg_nn_reg"):
        if not len(style.select(df, benchmark=bench, method=m)):
            continue
        Ns, errs = [], []
        for N in sorted(int(x) for x in
                        style.select(df, benchmark=bench, method=m)["degree"].dropna().unique()):
            s = style.select(df, benchmark=bench, method=m, degree=N)
            s = s.dropna(subset=["l2_rho"])
            s = s[s["l2_rho"] > 0]
            if len(s) == 0:
                continue
            Ns.append(N)
            errs.append(s.sort_values("cells")["l2_rho"].iloc[-1])   # finest mesh
        if Ns:
            ax.semilogy(Ns, errs, **style.plot_kwargs(m, linewidth=1.3))
    if len(sub):
        import matplotlib.transforms as _mt
        lo, hi = min(TRAIN_DEGREES), max(TRAIN_DEGREES)
        ax.axvspan(lo - 0.3, hi + 0.3, color="0.9", zorder=0)
        # x in data coords (band centre), y in axes fraction (just below the top,
        # so it sits inside the shaded band and clear of the panel label).
        trans = _mt.blended_transform_factory(ax.transData, ax.transAxes)
        # Bottom of the shaded band: the curves enter the panel at the top
        # left, so the band's lower edge is the one place no line crosses.
        ax.text(0.5 * (lo + hi), 0.03, "trained region", fontsize=6.2,
                color="0.4", ha="center", va="bottom", transform=trans)
    ax.set_xlabel(r"polynomial degree $N$ (-)")
    ax.set_ylabel(r"$L^2$ error, finest mesh (-)")
    style.panel_title(ax, "(c)  degree sensitivity")
    ax.legend(loc="lower left", fontsize=6.2, frameon=True, framealpha=1.0,
              facecolor="white", edgecolor="0.85", borderpad=0.3)


def _overhead(df, ax):
    sub = df.dropna(subset=["indicator_time_s", "walltime_s", "n_steps"])
    sub = sub[(sub["indicator_time_s"] > 0) & (sub["walltime_s"] > 0) &
              (sub["n_steps"] > 0)]
    style.require(len(sub) > 0,
                  "no indicator-timing data; the microbenchmark produced only "
                  "NaN (methods without an exposed indicator callable)")
    methods, fracs = [], []
    for m in style.methods_present(sub):
        s = sub[sub["method"] == m]
        # per-step indicator cost / per-step wall-clock, rough RK-stage-agnostic.
        frac = (s["indicator_time_s"] * s["n_steps"] / s["walltime_s"]).to_numpy()
        frac = frac[np.isfinite(frac)]
        if frac.size:
            methods.append(m)
            fracs.append(100.0 * np.median(frac))
    style.require(methods, "no method exposes an indicator timing")
    colors = [style.mstyle(m).color for m in methods]
    tags = [style.mstyle(m).tag for m in methods]
    ax.bar(range(len(methods)), fracs, color=colors, edgecolor="0.2",
           linewidth=0.4)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(tags, fontsize=7)
    ax.set_ylabel("indicator share of wall-clock (%)")
    style.panel_title(ax, "(d)  indicator overhead")


if __name__ == "__main__":
    main()
