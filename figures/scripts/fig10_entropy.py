#!/usr/bin/env python3
"""
fig10_entropy.py: Figure 10.

Semidiscrete entropy budget on two cases: the Sedov blast (strong shock) and
Kelvin-Helmholtz (smooth shear).  The preregistered expectation is that every
blending method has dS/dt <= 0 up to time-integration error for any alpha,
learned or classical, while the naive conservative-variable artificial-viscosity
route may show small positive excursions.

Panels (2x2):
  (a) dS/dt vs time, Sedov, all methods (zero line marked);
  (b) cumulative integral of dS/dt vs time, Sedov;
  (c) dS/dt vs time, Kelvin-Helmholtz;
  (d) cumulative integral, Kelvin-Helmholtz.

Data (per method, finest mesh at the chosen degree):
  results.csv                      -> run_id
  raw/<run_id>/entropy_audit.csv   -> t, S, dS/dt
"""

from __future__ import annotations

import numpy as np

import style


# The entropy comparison pairs the shock-dominated extreme (the 2D
# Sedov blast: indicator hardly matters, budgets indistinguishable) with the
# case where the methods separate (Shu-Osher: the viscosity route dissipates
# several times more than any blending method).  The figure MUST show exactly
# these two cases because the figure caption quotes them; a silent
# fallback here once produced a figure whose panels contradicted the prose.
CASES = [("sedov_2d", 5), ("shu_osher", 5)]
FALLBACK = {"sedov_2d": "sedov_1d"}


def _series(df, benchmark, degree):
    """{method: (t, dSdt)} for every method with an entropy audit."""
    out = {}
    for m in style.methods_present(style.select(df, benchmark=benchmark,
                                                degree=degree)):
        try:
            row = style.pick_one(df, f"{benchmark}/{m}", benchmark=benchmark,
                                 method=m, degree=degree)
            t, S, dSdt = style.load_entropy(row["run_id"])
        except style.MissingData:
            continue
        # A run that never evolves (the stalled M2 Sedov case) records only a
        # handful of audit samples; a one-point line is invisible and its
        # zero cumulative budget misleads, so omit it and say so in the
        # caption.
        if t.size < 5:
            print(f"[fig10] {benchmark}/{m}: degenerate "
                  f"({t.size} audit sample(s)), omitted")
            continue
        out[m] = (t, dSdt)
    return out


@style.figure_main
def main():
    df = style.load_results(phase_hint="matrix_2d_cheap")

    resolved = []
    for bench, deg in CASES:
        sub = style.select(df, benchmark=bench)
        if len(sub) == 0 and bench in FALLBACK:
            bench = FALLBACK[bench]
            sub = style.select(df, benchmark=bench)
        if len(sub) == 0:
            continue
        resolved.append((bench, style.preferred_degree(sub, deg)))
    style.require(resolved,
                  "no Sedov or Kelvin-Helmholtz runs with an entropy audit; "
                  "run the matrix first")

    fig, axes = style.new_fig(w=style.W_SINGLE, h=style.W_SINGLE * 0.80,
                              nrows=2, ncols=2)

    for col, (bench, deg) in enumerate(resolved[:2]):
        series = _series(df, bench, deg)
        axr = axes[0, col]
        axc = axes[1, col]
        if not series:
            for ax in (axr, axc):
                ax.text(0.5, 0.5, f"no entropy audit for\n{style.BENCH_LABEL.get(bench, bench)}",
                        transform=ax.transAxes, ha="center", va="center",
                        fontsize=7.5)
            continue
        peak = 0.0
        for m, (t, dSdt) in series.items():
            axr.plot(t, dSdt, **style.plot_kwargs(m, marker="", linewidth=1.1))
            axc.plot(t, style.cumulative_trapz(t, dSdt),
                     **style.plot_kwargs(m, marker="", linewidth=1.1))
            import numpy as _np
            peak = max(peak, float(_np.nanmax(_np.abs(dSdt))))
        # The blast onset produces a huge dS/dt spike at t=0 that flattens the
        # sustained signal on a linear axis; a symmetric-log scale shows both the
        # spike and that dS/dt stays <= 0 afterwards.
        if peak > 0:
            axr.set_yscale("symlog", linthresh=max(peak * 1e-3, 1e-6))
        axr.axhline(0.0, color="0.4", lw=0.7, ls=":")
        axr.set_xlabel(r"$t$ (s)")
        axr.set_ylabel(r"$\dot{\mathcal{S}}$ (J K$^{-1}$ s$^{-1}$)")
        axc.set_xlabel(r"$t$ (s)")
        axc.set_ylabel(r"$\int_0^t \dot{\mathcal{S}}\,dt'$ (J K$^{-1}$)")
        style.panel_title(axr, f"({'ac'[col]})  {style.BENCH_LABEL.get(bench, bench)}")
        style.panel_title(axc, f"({'bd'[col]})  cumulative, "
                               f"{style.BENCH_LABEL.get(bench, bench)}")
        if col == 0:
            _h, _l = axr.get_legend_handles_labels()
            style.top_legend(fig, _h, _l, ncol=len(_l))
        # Print the final cumulative budgets so the prose ratio (viscosity vs
        # blending total dissipation) is checked against the drawn data.
        finals = {m: style.cumulative_trapz(t, d)[-1]
                  for m, (t, d) in series.items()}
        print(f"[fig10] {bench} N={deg} cumulative budgets: " +
              ", ".join(f"{style.mstyle(m).tag}={v:.4g}"
                        for m, v in finals.items()))

    style.savefig(fig, "F10_entropy")


if __name__ == "__main__":
    main()
