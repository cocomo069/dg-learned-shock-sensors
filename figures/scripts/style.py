"""
figures/scripts/style.py: shared style, data access and drawing helpers.

Every ``figNN_*.py`` script imports this module and nothing else from the
repository.  The contract is deliberately narrow: figures read

  * ``experiments/results/results.csv``            (scalars, one row per run)
  * ``experiments/results/raw/<run_id>/snapshot.h5``      (final state)
  * ``experiments/results/raw/<run_id>/alpha.h5``         (alpha(x, t))
  * ``experiments/results/raw/<run_id>/entropy_audit.csv``(t, S, dS/dt)
  * ``reference/exact/*.csv``                             (x, rho, u, p)

and never a live solver.  A figure whose inputs are missing prints

    [figNN] SKIPPED: ... run `--phase X` first

and exits 0, so ``make figures`` keeps going while the matrix fills in.

Design choices: matplotlib only, serif text, Okabe-Ito colour-blind
safe palette, fixed method colours so M1..M6 mean the same thing in every panel,
PDF (vector, for LaTeX) plus 300 dpi PNG (for slides/README) written to
``figures/``.
"""

from __future__ import annotations

import os
import sys
import glob
from dataclasses import dataclass

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", ".."))
RESULTS_DIR = os.path.join(REPO, "experiments", "results")
RESULTS_CSV = os.path.join(RESULTS_DIR, "results.csv")
# Raw per-run output (HDF5 snapshots, alpha histories, entropy audits) is not in the
# repository. Point LSC_RAW_DIR at a directory produced by experiments/run_matrix.jl.
RAW_DIR = os.environ.get("LSC_RAW_DIR", os.path.join(RESULTS_DIR, "raw"))
REF_DIR = os.path.join(REPO, "reference", "exact")
CPP_DIR = os.path.join(REPO, "reference", "cpp")
# Figures are written to figures/ unless LSC_FIG_OUT says otherwise.
OUT_DIR = os.environ.get("LSC_FIG_OUT", os.path.join(REPO, "figures"))
TRAINING_RUNS = os.path.join(REPO, "training", "runs")


# --------------------------------------------------------------------------
# Graceful failure
# --------------------------------------------------------------------------

class MissingData(Exception):
    """Raised when a figure's inputs have not been produced yet."""


def require(condition, message):
    """Assert an input exists; otherwise abort the figure with a useful hint."""
    if not condition:
        raise MissingData(message)


def figure_main(func):
    """
    Decorator for a figure script's ``main``.  Converts MissingData into a
    one-line SKIPPED message and exit code 0, so a partially filled matrix does
    not break the whole figure target.
    """

    def wrapper():
        tag = os.path.splitext(os.path.basename(sys.argv[0]))[0]
        try:
            func()
        except MissingData as exc:
            print(f"[{tag}] SKIPPED: {exc}", file=sys.stderr)
            sys.exit(0)
        except ImportError as exc:  # h5py / pandas absent
            print(f"[{tag}] SKIPPED: missing Python package ({exc}). "
                  f"pip install -r figures/scripts/requirements.txt", file=sys.stderr)
            sys.exit(0)

    return wrapper


# --------------------------------------------------------------------------
# Method identity, M1..M6.  Fixed across every figure.
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class MethodStyle:
    key: str
    tag: str          # M1..M6
    label: str        # legend text
    short: str        # table header text
    color: str
    marker: str
    linestyle: str


# Okabe-Ito colour-blind safe palette.
OKABE_ITO = {
    "black":      "#000000",
    "orange":     "#E69F00",
    "sky":        "#56B4E9",
    "green":      "#009E73",
    "yellow":     "#F0E442",
    "blue":       "#0072B2",
    "vermillion": "#D55E00",
    "purple":     "#CC79A7",
    "grey":       "#808080",
}

# Legend text is prose : the M1..M6 tags are the study's own method names
# from docs/methods.md, never the internal code keys ("hg_classical" etc.).  Single
# hyphens only: matplotlib renders "--" literally, not as an en-dash.
METHODS = {
    "hg_classical": MethodStyle("hg_classical", "M1", "M1 HG blending (classical)",
                                "HG classical", OKABE_ITO["blue"], "o", "-"),
    "pp_visc":      MethodStyle("pp_visc", "M2", "M2 Persson-Peraire viscosity",
                                "PP viscosity", OKABE_ITO["vermillion"], "s", "--"),
    "hg_nn_class":  MethodStyle("hg_nn_class", "M3", "M3 HG + learned classifier",
                                "HG + NN class.", OKABE_ITO["green"], "^", "-"),
    "hg_nn_reg":    MethodStyle("hg_nn_reg", "M4", "M4 HG + learned regression",
                                "HG + NN regr.", OKABE_ITO["purple"], "v", "-."),
    "pp_nn_visc":   MethodStyle("pp_nn_visc", "M5", "M5 learned viscosity (PP route)",
                                "PP + NN visc.", OKABE_ITO["orange"], "D", "--"),
    "idp":          MethodStyle("idp", "M6", "M6 HG + IDP subcell limiting",
                                "HG + IDP", OKABE_ITO["sky"], "P", ":"),
}

METHOD_ORDER = ["hg_classical", "pp_visc", "hg_nn_class",
                "hg_nn_reg", "pp_nn_visc", "idp"]

# The four-method subsets used in the 2D panel figures.
FOUR_METHODS = ["hg_classical", "pp_visc", "hg_nn_class", "idp"]

REFERENCE_STYLE = dict(color=OKABE_ITO["black"], linestyle="-", linewidth=1.0,
                       zorder=1, label="reference")

BENCH_LABEL = {
    "sod": "Sod shock tube",
    "shu_osher": "Shu-Osher",
    "sedov_1d": "Sedov blast (1D)",
    "sedov_2d": "Sedov blast (2D)",
    "isentropic_vortex": "Isentropic vortex",
    "riemann2d_cfg3": "2D Riemann, config 3",
    "double_mach": "Double Mach reflection",
    "forward_step": "Forward-facing step, Mach 3",
    "kelvin_helmholtz": "Kelvin-Helmholtz",
}


def mstyle(key):
    return METHODS.get(key, MethodStyle(key, "??", key, key,
                                        OKABE_ITO["grey"], "x", "-"))


def plot_kwargs(key, **over):
    m = mstyle(key)
    kw = dict(color=m.color, linestyle=m.linestyle, marker=m.marker,
              markersize=4, linewidth=1.4, label=m.label)
    kw.update(over)
    return kw


# --------------------------------------------------------------------------
# rcParams
# --------------------------------------------------------------------------

# Export resolution.  dpi >= 400 for line art / small text.
DPI = 400


def apply_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman",
                       "Nimbus Roman", "Liberation Serif", "serif"],
        # STIX mathtext, matched to a serif body font.
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.linewidth": 0.6,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "lines.solid_capstyle": "round",
        # constrained_layout beats tight_layout for multipanel figures.
        "figure.constrained_layout.use": True,
        "figure.constrained_layout.h_pad": 0.03,
        "figure.constrained_layout.w_pad": 0.03,
        "figure.dpi": 110,
        "savefig.dpi": DPI,
        "savefig.bbox": "tight",
        # pad_inches ~0.08, NOT 0 (0 clips labels at the canvas edge).
        "savefig.pad_inches": 0.08,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


apply_style()

# --------------------------------------------------------------------------
# Printed widths.  Design every figure at its final width and
# insert at 100%; never let the document scale it.
#   * REVTeX single-column (preprint): full text width ~17.8 cm.
#   * REVTeX two-column (reprint): one column ~8.6 cm; span (figure*) ~18 cm.
# Constants are inches (matplotlib's figsize unit).
# --------------------------------------------------------------------------
_CM = 1.0 / 2.54
W_SINGLE = 17.8 * _CM     # 7.01 in , single-column full text width
W_COL = 8.6 * _CM         # 3.39 in , two-column, one column
W_SPAN = 18.0 * _CM       # 7.09 in , two-column, full span (figure*)

# Back-compatible aliases.
COL_W = W_COL
FULL_W = W_SINGLE


def new_fig(w=W_SINGLE, h=None, **kw):
    h = h if h is not None else w * 0.62
    kw.setdefault("layout", "constrained")
    return plt.subplots(figsize=(w, h), **kw)


def savefig(fig, name):
    """Write ``figures/{name}.pdf`` and ``.png`` (>= 400 dpi)."""
    os.makedirs(OUT_DIR, exist_ok=True)
    stem = os.path.join(OUT_DIR, name)
    fig.savefig(stem + ".pdf")
    fig.savefig(stem + ".png", dpi=DPI)
    plt.close(fig)
    print(f"wrote {stem}.pdf and {stem}.png")


# --------------------------------------------------------------------------
# results.csv
# --------------------------------------------------------------------------

RESULT_COLUMNS = [
    "run_id", "phase", "method", "benchmark", "dim", "degree", "cells", "cfl",
    "completed", "fail_reason", "t_final",
    "l1_rho", "l2_rho", "tv_rho", "overshoot", "undershoot",
    "alpha_mean", "alpha_max_seen", "flagged_frac", "false_positive_frac",
    "entropy_cum", "entropy_max_violation", "entropy_n_violations",
    "walltime_s", "dof", "n_steps", "indicator_time_s",
    "seed", "julia_threads", "timestamp",
]


def load_results(path=RESULTS_CSV, phase_hint="baselines"):
    """
    Load ``results.csv`` into a pandas DataFrame.

    ``completed`` is coerced to bool; every numeric column to float/int.
    Raises MissingData with an actionable hint when the file is absent or empty.
    """
    import pandas as pd

    require(os.path.isfile(path),
            f"no {os.path.relpath(path, REPO)}; run "
            f"`julia --project experiments/run_matrix.jl --phase {phase_hint}` first")
    df = pd.read_csv(path)
    require(len(df) > 0,
            f"{os.path.relpath(path, REPO)} is empty; run "
            f"`--phase {phase_hint}` first")
    missing = [c for c in RESULT_COLUMNS if c not in df.columns]
    require(not missing,
            f"{os.path.relpath(path, REPO)} is missing columns {missing}; it was "
            f"written by an older schema, delete it and rerun the phase")
    df["completed"] = (df["completed"].astype(str).str.lower()
                       .isin(("true", "1", "yes")))
    for c in ("dim", "degree", "cells", "dof", "n_steps",
              "entropy_n_violations", "seed", "julia_threads"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ("cfl", "t_final", "l1_rho", "l2_rho", "tv_rho", "overshoot",
              "undershoot", "alpha_mean", "alpha_max_seen", "flagged_frac",
              "false_positive_frac", "entropy_cum", "entropy_max_violation",
              "walltime_s", "indicator_time_s"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def select(df, completed_only=True, **kw):
    """``select(df, benchmark='sod', degree=5)`` -> filtered DataFrame."""
    out = df
    if completed_only:
        out = out[out["completed"]]
    for k, v in kw.items():
        if v is None:
            continue
        if isinstance(v, (list, tuple, set)):
            out = out[out[k].isin(list(v))]
        else:
            out = out[out[k] == v]
    return out


def pick_one(df, what, **kw):
    """Select exactly one run; the finest mesh wins if several match."""
    sub = select(df, **kw)
    require(len(sub) > 0,
            f"no completed run for {what} ({kw}); run the matching phase first")
    return sub.sort_values("cells").iloc[-1]


def preferred_degree(df, wanted=5):
    """The requested degree if present, else the closest available one."""
    have = sorted(set(int(d) for d in df["degree"].dropna()))
    require(have, "no degrees present in results.csv")
    return wanted if wanted in have else min(have, key=lambda d: abs(d - wanted))


# --------------------------------------------------------------------------
# Per-run artifacts
# --------------------------------------------------------------------------

def run_dir(run_id):
    return os.path.join(RAW_DIR, str(run_id))


def parse_run_id(run_id):
    """
    Split a run_id into its parts.  Format (experiments/README.md):
      {phase}[.{tag}]__{benchmark}__{method}__N{degree}__L{mesh}__C{cells}
    Returns a dict; ``tag`` is "" when the phase carried no ablation/label.
    The tag is the only place a knob like ``positivity_on`` / ``positivity_off``
    is recorded (there is no positivity column in results.csv), so figures that
    pair ablation arms read it from here.
    """
    s = str(run_id)
    head, *rest = s.split("__")
    if "." in head:
        phase, tag = head.split(".", 1)
    else:
        phase, tag = head, ""
    out = {"phase": phase, "tag": tag, "benchmark": None, "method": None,
           "degree": None, "mesh": None, "cells": None}
    if len(rest) >= 2:
        out["benchmark"] = rest[0]
        out["method"] = rest[1]
    for token in rest[2:]:
        if token.startswith("N"):
            out["degree"] = _safe_int(token[1:])
        elif token.startswith("L"):
            out["mesh"] = _safe_int(token[1:])
        elif token.startswith("C"):
            out["cells"] = _safe_int(token[1:])
    return out


def _safe_int(s):
    try:
        return int(s)
    except (TypeError, ValueError):
        return None


def add_run_tags(df):
    """Add a ``tag`` column parsed from run_id (for ablation-arm pairing)."""
    df = df.copy()
    df["tag"] = df["run_id"].map(lambda r: parse_run_id(r)["tag"])
    return df


def _h5py():
    import h5py
    return h5py


def load_snapshot(run_id):
    """
    Read ``snapshot.h5`` -> dict with keys
    ``u`` (nvars, nnodes[, nnodes], nelem), ``xyz``, ``x_cut``, ``rho_cut``,
    ``rho_ref_cut``, ``t`` and the file attributes.
    """
    h5py = _h5py()
    path = os.path.join(run_dir(run_id), "snapshot.h5")
    require(os.path.isfile(path),
            f"no snapshot for run {run_id}; rerun that row "
            f"(delete it from results.csv and rerun the phase)")
    out = {}
    with h5py.File(path, "r") as f:
        # Julia/HDF5.jl writes column-major, so h5py reads the axes reversed. Restore
        # the documented (nvars, nnodes[, nnodes], nelem) order by reversing all axes.
        u = np.array(f["u"])
        xyz = np.array(f["node_coordinates"])
        out["u"] = np.transpose(u, tuple(reversed(range(u.ndim))))
        out["xyz"] = np.transpose(xyz, tuple(reversed(range(xyz.ndim))))
        for k in ("x_cut", "rho_cut", "rho_ref_cut"):
            if k in f:
                out[k] = np.array(f[k])
        out["t"] = float(np.array(f["t"]).ravel()[0])
        out["attrs"] = {k: f.attrs[k] for k in f.attrs}
    return out


def load_alpha(run_id):
    """Read ``alpha.h5`` -> (t (nt,), alpha (nt, nelem), x_centroids (nelem,))."""
    h5py = _h5py()
    path = os.path.join(run_dir(run_id), "alpha_history.h5")
    require(os.path.isfile(path),
            f"no alpha.h5 for run {run_id}; the AlphaRecorderCallback did not "
            f"run, rerun that row")
    with h5py.File(path, "r") as f:
        t = np.array(f["t"]).ravel()
        a = np.squeeze(np.array(f["alpha"]))      # drop any trailing singleton axis
        xc = np.squeeze(np.array(f["x_centroids"]))
    if a.ndim == 2 and a.shape[0] != t.size and a.shape[1] == t.size:
        a = a.T                                   # tolerate a transposed dump
    return t, a, xc


def load_entropy(run_id):
    """Read ``entropy_audit.csv`` -> (t, S, dSdt) arrays."""
    import pandas as pd
    path = os.path.join(run_dir(run_id), "entropy_audit.csv")
    require(os.path.isfile(path),
            f"no entropy_audit.csv for run {run_id}; rerun that row")
    d = pd.read_csv(path)
    cols = {c.lower().strip(): c for c in d.columns}
    require("t" in cols, f"{path} has no `t` column")
    scol = cols.get("s", cols.get("entropy"))
    dcol = cols.get("dsdt", cols.get("entropy_timederivative"))
    require(scol is not None and dcol is not None,
            f"{path} lacks S / dSdt columns")
    return (d[cols["t"]].to_numpy(float),
            d[scol].to_numpy(float),
            d[dcol].to_numpy(float))


def load_reference_csv(benchmark, scheme=None):
    """
    Best (largest ``n``) ``reference/exact/{benchmark}_{n}_{scheme}.csv``.
    Returns (x, rho) or None when no such file exists.
    """
    pattern = os.path.join(
        REF_DIR, f"{benchmark}_*_{scheme}.csv" if scheme else f"{benchmark}_*.csv")
    best, bestn = None, -1
    for p in glob.glob(pattern):
        stem = os.path.splitext(os.path.basename(p))[0]
        parts = stem.split("_")
        try:
            n = max(int(q) for q in parts if q.isdigit())
        except ValueError:
            n = 0
        if n > bestn:
            best, bestn = p, n
    if best is None:
        return None
    import pandas as pd
    d = pd.read_csv(best)
    cols = {c.lower().strip(): c for c in d.columns}
    if "x" not in cols or "rho" not in cols:
        return None
    x = d[cols["x"]].to_numpy(float)
    r = d[cols["rho"]].to_numpy(float)
    o = np.argsort(x)
    return x[o], r[o]


def cut_profile(run_id, snap=None):
    """
    The uniform-grid density cut written by the driver, with the reference if
    one was available.  Returns (x, rho, rho_ref-or-None).
    """
    snap = snap if snap is not None else load_snapshot(run_id)
    require("x_cut" in snap and "rho_cut" in snap,
            f"snapshot for {run_id} predates the /x_cut schema; rerun that row")
    ref = snap.get("rho_ref_cut")
    if ref is not None and not np.any(np.isfinite(ref)):
        ref = None
    return snap["x_cut"], snap["rho_cut"], ref


# --------------------------------------------------------------------------
# 2D field plotting from a snapshot
# --------------------------------------------------------------------------

def element_field(snap, var="rho", gamma=1.4):
    """
    Derived nodal field from a 2D snapshot.

    ``var`` in {rho, p, u, v, vmag, mach, schlieren}.  Returns an array shaped
    (nnodes, nnodes, nelem) matching ``snap['xyz'][k]``.
    """
    u = snap["u"]
    if u.ndim != 4:
        raise MissingData("element_field expects a 2D snapshot (u has 4 axes)")
    rho = u[0]
    mx, my, E = u[1], u[2], u[3]
    vx, vy = mx / rho, my / rho
    if var == "rho":
        return rho
    if var == "u":
        return vx
    if var == "v":
        return vy
    if var == "vmag":
        return np.hypot(vx, vy)
    p = (gamma - 1.0) * (E - 0.5 * rho * (vx ** 2 + vy ** 2))
    if var == "p":
        return p
    if var == "mach":
        return np.hypot(vx, vy) / np.sqrt(np.maximum(gamma * p / rho, 1e-30))
    if var == "schlieren":
        return _schlieren(snap, rho)
    raise ValueError(f"unknown field {var!r}")


def _schlieren(snap, rho):
    """
    Numerical Schlieren  exp(-k |grad rho| / max|grad rho|), gradients taken
    per element by finite differences on the (non-uniform) LGL node grid.
    """
    xyz = snap["xyz"]
    x, y = xyz[0], xyz[1]
    gx = np.zeros_like(rho)
    gy = np.zeros_like(rho)
    n = rho.shape[0]
    for e in range(rho.shape[2]):
        xi = x[:, 0, e]
        eta = y[0, :, e]
        if n > 1:
            gx[:, :, e] = np.gradient(rho[:, :, e], xi, axis=0)
            gy[:, :, e] = np.gradient(rho[:, :, e], eta, axis=1)
    g = np.hypot(gx, gy)
    gmax = np.nanmax(g)
    if not np.isfinite(gmax) or gmax <= 0:
        return np.ones_like(g)
    return np.exp(-20.0 * g / gmax)


def plot_field_2d(ax, snap, var="rho", cmap=None, vmin=None, vmax=None,
                  gamma=1.4, rasterized=True):
    """
    Draw a 2D DG field as one PolyCollection of node-sub-quadrilaterals, so
    element boundaries stay sharp (no cross-element interpolation).
    Returns the collection (pass it to ``fig.colorbar``).
    """
    f = element_field(snap, var=var, gamma=gamma)
    xyz = snap["xyz"]
    x, y = xyz[0], xyz[1]
    n, _, nel = f.shape
    if n < 2:
        raise MissingData("cannot draw a degree-0 field")

    # Corner indices of every sub-quad, vectorised over elements.
    i0, j0 = np.meshgrid(np.arange(n - 1), np.arange(n - 1), indexing="ij")
    i0 = i0.ravel()
    j0 = j0.ravel()
    verts = np.empty(((n - 1) * (n - 1) * nel, 4, 2), dtype=float)
    vals = np.empty((n - 1) * (n - 1) * nel, dtype=float)
    k = 0
    m = i0.size
    for e in range(nel):
        xs, ys, fs = x[:, :, e], y[:, :, e], f[:, :, e]
        quad = np.stack([
            np.stack([xs[i0, j0], ys[i0, j0]], axis=-1),
            np.stack([xs[i0 + 1, j0], ys[i0 + 1, j0]], axis=-1),
            np.stack([xs[i0 + 1, j0 + 1], ys[i0 + 1, j0 + 1]], axis=-1),
            np.stack([xs[i0, j0 + 1], ys[i0, j0 + 1]], axis=-1),
        ], axis=1)
        verts[k:k + m] = quad
        vals[k:k + m] = 0.25 * (fs[i0, j0] + fs[i0 + 1, j0] +
                                fs[i0 + 1, j0 + 1] + fs[i0, j0 + 1])
        k += m

    if cmap is None:
        cmap = "Greys_r" if var == "schlieren" else "viridis"
    pc = PolyCollection(verts, array=vals, cmap=cmap, edgecolors="none",
                        rasterized=rasterized)
    if vmin is not None or vmax is not None:
        pc.set_clim(vmin, vmax)
    ax.add_collection(pc)
    ax.set_xlim(np.nanmin(x), np.nanmax(x))
    ax.set_ylim(np.nanmin(y), np.nanmax(y))
    ax.set_aspect("equal")
    ax.grid(False)
    return pc


def contour_field_2d(ax, snap, var="rho", levels=30, gamma=1.4, **kw):
    """
    Line contours from the scattered nodes (Delaunay-based).  Used for the
    Sedov panel where contours are drawn rather than a colour field.
    """
    import matplotlib.tri as mtri
    f = element_field(snap, var=var, gamma=gamma)
    xyz = snap["xyz"]
    x, y = xyz[0].ravel(), xyz[1].ravel()
    tri = mtri.Triangulation(x, y)
    kw.setdefault("linewidths", 0.4)
    kw.setdefault("colors", "k")
    cs = ax.tricontour(tri, f.ravel(), levels=levels, **kw)
    ax.set_aspect("equal")
    ax.grid(False)
    return cs


# --------------------------------------------------------------------------
# Small utilities
# --------------------------------------------------------------------------

def panel_label(ax, text, loc="upper left", **kw):
    xy = {"upper left": (0.02, 0.98), "upper right": (0.98, 0.98),
          "lower left": (0.02, 0.02), "lower right": (0.98, 0.02)}[loc]
    ha = "left" if "left" in loc else "right"
    va = "top" if "upper" in loc else "bottom"
    kw.setdefault("fontsize", 8)
    ax.text(*xy, text, transform=ax.transAxes, ha=ha, va=va, **kw)


def panel_title(ax, text):
    """Panel label OUTSIDE the axes (left-aligned title). For line/scatter
    panels this can never collide with data or a legend; keep in-axes
    panel_label only for 2D image panels, where a boxed label is standard."""
    ax.set_title(text, loc="left", fontsize=8, pad=3)


def method_legend(fig, keys=None, ncol=3, **kw):
    keys = keys or METHOD_ORDER
    handles = [plt.Line2D([], [], **plot_kwargs(k)) for k in keys]
    kw.setdefault("loc", "lower center")
    kw.setdefault("bbox_to_anchor", (0.5, -0.02))
    fig.legend(handles=handles, ncol=ncol, **kw)


def observed_order(dof, err, dim=2):
    """
    Observed convergence order between consecutive (DOF, error) pairs.
    h ~ DOF^(-1/dim), so p = -log(e2/e1) / log((dof2/dof1)^(1/dim)) * ... see below.
    """
    dof = np.asarray(dof, float)
    err = np.asarray(err, float)
    o = np.argsort(dof)
    dof, err = dof[o], err[o]
    with np.errstate(divide="ignore", invalid="ignore"):
        p = -np.log(err[1:] / err[:-1]) / (np.log(dof[1:] / dof[:-1]) / dim)
    return dof[1:], p


def nan_safe_min(*arrays):
    vals = [np.nanmin(a) for a in arrays if a is not None and np.any(np.isfinite(a))]
    return min(vals) if vals else 0.0


def nan_safe_max(*arrays):
    vals = [np.nanmax(a) for a in arrays if a is not None and np.any(np.isfinite(a))]
    return max(vals) if vals else 1.0


def methods_present(df, order=None):
    """Methods that actually appear in ``df``, in canonical M1..M6 order."""
    order = order or METHOD_ORDER
    have = set(df["method"].dropna().astype(str))
    return [m for m in order if m in have]


def sci_latex(x, sig=2):
    """
    Format a float as mathtext ``a\\times 10^{b}`` (never the Python ``1e+06``
    form, which prints ``1e + 06``).  Used for annotations inside figures.
    """
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    if x == 0:
        return "0"
    exp = int(np.floor(np.log10(abs(x))))
    mant = x / (10.0 ** exp)
    if -2 <= exp <= 3:
        return f"{x:.{sig}g}"
    return rf"${mant:.{sig}g}\times 10^{{{exp}}}$"


# --------------------------------------------------------------------------
# Training-run artifacts (Fig 12 confusion/ROC, and the README numbers).
#
# A trained model lives in ``training/runs/<name>/`` with:
#   metrics.json         summary block (val confusion, roc_auc, hyperparameters,
#                        wall_seconds, n_parameters, train_stats/val_stats, ...)
#   config.json          model_config + CLI args
#   history.csv          per-epoch training curve
#   eval_test.csv        per-group / per-degree confusion + metrics on the
#                        held-out NAMED benchmarks (the leakage-safe test split)
#   eval_test_roc.csv    ROC sweep points (group, degree, in_distribution,
#                        fpr, tpr, threshold)
#   weights.json         exported MLP (feature_config_hash embedded)
#
# The production runs are ``modelA`` (classifier, Model A) and ``modelB``
# (regressor, Model B); ``modelC`` is the viscosity-amount regressor.  The
# smoke runs (``smokeA``/``smokeB``) are the plumbing fallback.
# --------------------------------------------------------------------------

# Preferred run directory per logical model, best first.
TRAIN_RUN_PREF = {
    "A": ["modelA", "smokeA"],
    "B": ["modelB", "smokeB"],
    "C": ["modelC", "smokeC"],
}


def find_training_run(model="A"):
    """Absolute path of the best available run dir for ``model`` in {A,B,C}."""
    for name in TRAIN_RUN_PREF.get(model, [model]):
        d = os.path.join(TRAINING_RUNS, name)
        if os.path.isdir(d) and os.path.isfile(os.path.join(d, "metrics.json")):
            return d
    return None


def load_training_metrics(model="A"):
    """metrics.json for ``model`` -> dict.  MissingData if no run exists."""
    import json
    d = find_training_run(model)
    require(d is not None,
            f"no trained model {model}; run the training grid "
            f"(training/train.py --model {model}) first")
    with open(os.path.join(d, "metrics.json"), "r", encoding="utf-8") as fh:
        return json.load(fh)


def load_training_config(model="A"):
    import json
    d = find_training_run(model)
    require(d is not None, f"no trained model {model}")
    p = os.path.join(d, "config.json")
    require(os.path.isfile(p), f"no config.json for model {model}")
    with open(p, "r", encoding="utf-8") as fh:
        return json.load(fh)


def load_eval_test(model="A"):
    """eval_test.csv (per-group confusion / metrics) -> DataFrame."""
    import pandas as pd
    d = find_training_run(model)
    require(d is not None, f"no trained model {model}")
    p = os.path.join(d, "eval_test.csv")
    require(os.path.isfile(p),
            f"no eval_test.csv for model {model}; run training/eval.py "
            f"on the test split")
    return pd.read_csv(p)


def load_eval_roc(model="A"):
    """eval_test_roc.csv (ROC sweep) -> DataFrame."""
    import pandas as pd
    d = find_training_run(model)
    require(d is not None, f"no trained model {model}")
    p = os.path.join(d, "eval_test_roc.csv")
    require(os.path.isfile(p),
            f"no eval_test_roc.csv for model {model}; run training/eval.py "
            f"with --roc")
    return pd.read_csv(p)


def load_history(model="A"):
    """history.csv (training curve) -> DataFrame."""
    import pandas as pd
    d = find_training_run(model)
    require(d is not None, f"no trained model {model}")
    p = os.path.join(d, "history.csv")
    require(os.path.isfile(p), f"no history.csv for model {model}")
    return pd.read_csv(p)


def cumulative_trapz(t, y):
    """Cumulative trapezoidal integral of ``y`` over ``t`` (same length as t)."""
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    out = np.zeros_like(t)
    if t.size < 2:
        return out
    dt = np.diff(t)
    out[1:] = np.cumsum(0.5 * (y[1:] + y[:-1]) * dt)
    return out


def collect_finite_snapshots(df, benchmark, methods, prefer_degrees=(3, 5, 7)):
    """Load, per method, the finest 2D snapshot whose field is FINITE, choosing the
    degree that yields valid data for the most of ``methods`` (ties -> lower degree).
    Returns (degree, ordered dict {method: snapshot}) with only the methods that have a
    usable snapshot, so a caller can size its panel grid to what actually rendered and
    never draw a blank or blown-up panel.
    """
    best_deg, best = None, {}
    for deg in prefer_degrees:
        snaps = {}
        for m in methods:
            if not len(select(df, benchmark=benchmark, method=m, degree=deg)):
                continue
            try:
                row = pick_one(df, f"{benchmark}/{m}", benchmark=benchmark,
                               method=m, degree=deg)
                snap = load_snapshot(row["run_id"])
            except MissingData:
                continue
            if np.all(np.isfinite(snap["u"])):
                snaps[m] = snap
        if len(snaps) > len(best):
            best_deg, best = deg, snaps
    return best_deg, best


def grid_for(n):
    """(nrows, ncols) for n panels: 1->1x1, 2->1x2, 3->1x3, 4->2x2, else 2xceil(n/2)."""
    import math
    return {1: (1, 1), 2: (1, 2), 3: (1, 3), 4: (2, 2)}.get(
        n, (2, math.ceil(n / 2)))


def top_legend(fig, handles, labels, ncol=None):
    """Place a horizontal legend in a clear band ABOVE all panels, never over data.
    constrained_layout reserves the space. Use for multi-panel figures whose per-axes
    legend would otherwise sit on the curves."""
    ncol = ncol or len(labels)
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.005),
               ncol=ncol, frameon=False, fontsize=7.3, columnspacing=1.3,
               handlelength=1.8, handletextpad=0.5, borderaxespad=0.0)
