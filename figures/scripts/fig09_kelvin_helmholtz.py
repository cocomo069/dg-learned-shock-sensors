#!/usr/bin/env python3
"""
fig09_kelvin_helmholtz.py: Figure 9.

Kelvin-Helmholtz instability: an under-resolved shear layer with no shocks.
Here over-triggering is the failure mode, a sensor that fires on the shear
layer dissipates the very vortices the simulation is meant to resolve.

Preferred layout (2x2): rows are two output times, columns are the classical
M1 and the learned M3 method, so the reader sees the roll-up develop and which
sensor keeps it sharp.  Because run_matrix.jl records a single final-state
snapshot per run, the two "times" are taken from two runs with different
t_final if they exist; otherwise the figure falls back to an M1-vs-M3
comparison at the single available time and says so.

Data:
  results.csv                    -> run_ids (kelvin_helmholtz)
  raw/<run_id>/snapshot.h5       -> /u, /node_coordinates, /t  (2D)
"""

from __future__ import annotations

import numpy as np

import style


BENCH = "kelvin_helmholtz"
WANT_DEGREE = 3
COL_METHODS = ["hg_classical", "hg_nn_class"]


def _finest_at(df, method, degree):
    sub = style.select(df, benchmark=BENCH, method=method, degree=degree)
    sub = sub.sort_values("cells")
    return None if len(sub) == 0 else sub.iloc[-1]


@style.figure_main
def main():
    df = style.load_results(phase_hint="matrix_2d_cheap")
    kh = style.select(df, benchmark=BENCH)
    style.require(len(kh) > 0,
                  "no Kelvin-Helmholtz runs; run `--phase matrix_2d_cheap`")
    degree = style.preferred_degree(kh, WANT_DEGREE)

    # Which methods have a usable snapshot, and at which times.
    loaded = {}
    for m in COL_METHODS:
        row = _finest_at(df, m, degree)
        if row is None:
            continue
        try:
            snap = style.load_snapshot(row["run_id"])
        except style.MissingData:
            continue
        loaded[m] = snap
    style.require(loaded, f"no Kelvin-Helmholtz snapshots at degree {degree}")

    times = sorted({round(float(s["t"]), 6) for s in loaded.values()})
    two_times = len(times) >= 2

    fig, axes = style.new_fig(w=style.W_SINGLE, h=style.W_SINGLE * 0.94,
                              nrows=2, ncols=2)

    if two_times:
        # rows = the two distinct times available, cols = the two methods.
        # (A single run only carries its own final time, so this branch
        # activates once runs at two t_final values are present.)
        t_lo, t_hi = times[0], times[-1]
        for j, m in enumerate(COL_METHODS):
            for i, tt in enumerate((t_lo, t_hi)):
                ax = axes[i, j]
                snap = loaded.get(m)
                if snap is None or round(float(snap["t"]), 6) != tt:
                    ax.text(0.5, 0.5, "not available", transform=ax.transAxes,
                            ha="center", va="center", fontsize=8)
                    ax.set_xticks([]); ax.set_yticks([])
                    continue
                _draw(ax, snap, f"{style.mstyle(m).tag}, $t={tt:g}$ s")
    else:
        # Fallback: M1 vs M3 at the single available time (top row), plus the
        # density difference and a shear-layer momentum-thickness cut (bottom).
        # The two density panels share one colour scale and one colorbar; with
        # independent autoscaled ranges the same colour would mean two
        # different densities and the visual comparison would be meaningless.
        t0 = times[0]
        vmin = min(np.nanmin(style.element_field(s, "rho"))
                   for s in loaded.values())
        vmax = max(np.nanmax(style.element_field(s, "rho"))
                   for s in loaded.values())
        pc = None
        for j, m in enumerate(COL_METHODS):
            ax = axes[0, j]
            if m in loaded:
                pc = _draw(ax, loaded[m],
                           f"{style.mstyle(m).tag}, $t={t0:g}$ s",
                           vmin=vmin, vmax=vmax)
            else:
                ax.text(0.5, 0.5, "not available", transform=ax.transAxes,
                        ha="center", va="center", fontsize=8)
                ax.set_xticks([]); ax.set_yticks([])
        if pc is not None:
            cb = fig.colorbar(pc, ax=[axes[0, 0], axes[0, 1]], shrink=0.85,
                              location="right", pad=0.02)
            cb.set_label(r"$\rho$ (kg m$^{-3}$)")
        _difference_panel(axes[1, 0], loaded)
        _mixing_cut(axes[1, 1], loaded)

    style.savefig(fig, "F09_kelvin_helmholtz")


def _draw(ax, snap, label, vmin=None, vmax=None):
    pc = style.plot_field_2d(ax, snap, var="rho", cmap="viridis",
                             vmin=vmin, vmax=vmax)
    ax.set_xlabel(r"$x$ (m)")
    ax.set_ylabel(r"$y$ (m)")
    style.panel_label(ax, label, color="white",
                      bbox=dict(boxstyle="round,pad=0.15", fc="black",
                                ec="none", alpha=0.45))
    return pc


def _difference_panel(ax, loaded):
    if not all(m in loaded for m in COL_METHODS):
        ax.text(0.5, 0.5, "need both M1 and M3\nfor the difference map",
                transform=ax.transAxes, ha="center", va="center", fontsize=7.5)
        ax.set_xticks([]); ax.set_yticks([])
        return
    r1 = style.element_field(loaded["hg_classical"], "rho")
    r3 = style.element_field(loaded["hg_nn_class"], "rho")
    if r1.shape != r3.shape:
        ax.text(0.5, 0.5, "meshes differ; no pointwise difference",
                transform=ax.transAxes, ha="center", va="center", fontsize=7.5)
        ax.set_xticks([]); ax.set_yticks([])
        return
    snap = dict(loaded["hg_classical"])
    diff = r3 - r1
    lim = float(np.nanmax(np.abs(diff))) or 1.0
    pc = style.plot_field_2d(ax, snap, var="rho", cmap="RdBu_r",
                             vmin=-lim, vmax=lim)
    pc.set_array(_cell_means(diff))
    pc.set_clim(-lim, lim)
    ax.figure.colorbar(pc, ax=ax, shrink=0.85, pad=0.02,
                       label=r"$\rho_{M3}-\rho_{M1}$ (kg m$^{-3}$)")
    ax.set_xlabel(r"$x$ (m)")
    ax.set_ylabel(r"$y$ (m)")
    style.panel_label(ax, "M3 $-$ M1", loc="upper left",
                      bbox=dict(boxstyle="round,pad=0.15", fc="white",
                                ec="none", alpha=0.8))


def _mixing_cut(ax, loaded):
    for m, snap in loaded.items():
        xyz = snap["xyz"]
        y = xyz[1].ravel()
        rho = style.element_field(snap, "rho").ravel()
        # density variance in horizontal strips = mixing-layer proxy
        edges = np.linspace(np.nanmin(y), np.nanmax(y), 41)
        mid = 0.5 * (edges[1:] + edges[:-1])
        var = np.full(mid.size, np.nan)
        for k in range(mid.size):
            sel = (y >= edges[k]) & (y < edges[k + 1])
            if np.any(sel):
                var[k] = np.nanstd(rho[sel])
        ax.plot(var, mid, **style.plot_kwargs(m, marker="", linewidth=1.2))
    ax.set_xlabel(r"$\sigma_\rho$ in $y$-strip (kg m$^{-3}$)")
    ax.set_ylabel(r"$y$ (m)")
    _h, _l = ax.get_legend_handles_labels()
    style.top_legend(ax.get_figure(), _h, _l, ncol=len(_l))
    style.panel_title(ax, "shear-layer mixing")


def _cell_means(f):
    n, _, nel = f.shape
    i0, j0 = np.meshgrid(np.arange(n - 1), np.arange(n - 1), indexing="ij")
    i0 = i0.ravel(); j0 = j0.ravel()
    out = np.empty((n - 1) * (n - 1) * nel)
    m = i0.size
    for e in range(nel):
        fs = f[:, :, e]
        out[e * m:(e + 1) * m] = 0.25 * (fs[i0, j0] + fs[i0 + 1, j0] +
                                         fs[i0 + 1, j0 + 1] + fs[i0, j0 + 1])
    return out


if __name__ == "__main__":
    main()
