#!/usr/bin/env python3
"""
fig01_schematic.py: Figure 1.

Schematic of the blended entropy-stable DGSEM operator, drawn entirely with
matplotlib patches (no solver data).  Two panels:

  (a) the dataflow of one right-hand-side evaluation, showing where the
      indicator alpha_e enters the blend
        u_dot = -(1 - alpha_e) R_DG(u) - alpha_e R_FV(u),
      with the entropy-stable surface coupling and the SSP time integrator;
  (b) the indicator internals, making explicit that the classical modal sensor
      and the learned network share the SAME clip + neighbour-smoothing tail
      (see docs/methods.md), so a comparison isolates the sensor and not its post-processing.

This figure never reads results and always renders.
"""

from __future__ import annotations

import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

import style


# --------------------------------------------------------------------------
# small drawing helpers
# --------------------------------------------------------------------------

def box(ax, xy, w, h, text, fc, ec="#222222", fontsize=8, lw=0.9, tc="#111111"):
    x, y = xy
    p = FancyBboxPatch((x, y), w, h,
                       boxstyle="round,pad=0.006,rounding_size=0.02",
                       linewidth=lw, edgecolor=ec, facecolor=fc, zorder=2)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, color=tc, zorder=3)
    return (x, y, w, h)


def arrow(ax, p0, p1, text=None, color="#333333", lw=1.0, rad=0.0,
          fontsize=7.5, dx=0.0, dy=0.02, connectionstyle=None, ls="-"):
    """Arrows route edge-to-edge and must NEVER pass under a box: a segment
    hidden behind a box reads as a connection to that box (a defect that
    shipped once). Route around with `rad`/`connectionstyle` instead."""
    cs = connectionstyle or f"arc3,rad={rad}"
    a = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=9,
                        linewidth=lw, color=color, linestyle=ls,
                        connectionstyle=cs, zorder=1.5)
    ax.add_patch(a)
    if text is not None:
        mx, my = 0.5 * (p0[0] + p1[0]) + dx, 0.5 * (p0[1] + p1[1]) + dy
        ax.text(mx, my, text, ha="center", va="center", fontsize=fontsize,
                color=color, zorder=3,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none",
                          alpha=0.85))


def right(b):
    x, y, w, h = b
    return (x + w, y + h / 2)


def left(b):
    x, y, w, h = b
    return (x, y + h / 2)


def top(b):
    x, y, w, h = b
    return (x + w / 2, y + h)


def bottom(b):
    x, y, w, h = b
    return (x + w / 2, y)


# --------------------------------------------------------------------------

@style.figure_main
def main():
    C = style.OKABE_ITO
    fig, (axA, axB) = style.new_fig(w=style.W_SINGLE, h=style.W_SINGLE * 0.46,
                                    ncols=2)

    # ----- panel (a): the blended right-hand side -----------------------
    ax = axA
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_aspect("equal")

    fc_state = "#EEF3F8"
    fc_dg = _tint(C["blue"])
    fc_fv = _tint(C["vermillion"])
    fc_ind = _tint(C["green"])
    fc_blend = "#FBF3D9"
    fc_time = "#ECECEC"

    b_u = box(ax, (0.02, 0.44), 0.16, 0.12, r"state $u_h$", fc_state)
    b_ind = box(ax, (0.24, 0.72), 0.30, 0.16,
                "indicator\n" + r"$\alpha_e \in [0,1]$", fc_ind, fontsize=8)
    b_dg = box(ax, (0.24, 0.46), 0.30, 0.14,
               "high-order DG\n(flux differencing)", fc_dg, fontsize=7.5)
    b_fv = box(ax, (0.24, 0.24), 0.30, 0.14,
               "low-order subcell FV", fc_fv, fontsize=7.5)
    b_bl = box(ax, (0.62, 0.42), 0.20, 0.20,
               r"blend" + "\n" + r"$(1-\alpha_e)R_{\mathrm{DG}}$"
               + "\n" + r"$+\,\alpha_e R_{\mathrm{FV}}$", fc_blend, fontsize=7)
    b_t = box(ax, (0.62, 0.10), 0.20, 0.13, "SSP-RK\nintegrator", fc_time,
              fontsize=7.5)

    # state feeds both operators and the indicator; every arrow runs
    # edge-to-edge through open space (nothing crosses a box).
    arrow(ax, right(b_u), left(b_dg), lw=1.1)
    arrow(ax, (0.10, 0.56), (0.24, 0.77), color=C["green"], lw=1.1,
          rad=0.25)                                   # state top -> indicator left
    # leaves the state box right of where the feedback arrow arrives, so the
    # two do not cross at the shared bottom edge.
    arrow(ax, (0.15, 0.44), left(b_fv), lw=1.1, rad=-0.25)  # state -> FV left
    # alpha enters the BLEND (that is where the coefficient appears in the
    # formula); a single green arrow, clear of the DG box.
    arrow(ax, right(b_ind), (0.66, 0.62), text=r"$\alpha_e$",
          color=C["green"], lw=1.1, rad=-0.25, fontsize=8, dx=0.01, dy=0.045)
    arrow(ax, right(b_dg), (0.62, 0.55), lw=1.1)
    arrow(ax, right(b_fv), (0.62, 0.48), lw=1.1, rad=-0.15)
    arrow(ax, bottom(b_bl), top(b_t), text=r"$\dot u_h$", dx=0.05)
    # feedback integrator -> state: leave the integrator heading LEFT along
    # y~0.16 and rise into the state box from BELOW, clearing the FV box's
    # lower-left corner (angle3 keeps the whole path outside every box).
    arrow(ax, left(b_t), (0.07, 0.44), color="#5f5f5f", lw=1.1,
          connectionstyle="angle3,angleA=180,angleB=270")
    ax.text(0.30, 0.115, "next stage", fontsize=6.8, color="#5f5f5f",
            ha="center")

    # annotation directly above the blend, short vertical connector.
    ax.text(0.78, 0.87, "entropy-stable\nsurface flux", fontsize=6.8,
            color="#555555", ha="center",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#cccccc",
                      lw=0.5))
    arrow(ax, (0.78, 0.81), (0.78, 0.63), color="#7a7a7a", lw=0.9, ls=(0, (3, 2)))

    style.panel_label(ax, "(a)", loc="upper left",
                      bbox=dict(boxstyle="round,pad=0.15", fc="white",
                                ec="none", alpha=0.7))

    # ----- panel (b): the indicator, classical vs learned ----------------
    ax = axB
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_aspect("equal")

    b_in = box(ax, (0.02, 0.44), 0.17, 0.12,
               r"element $u_e$", fc_state, fontsize=7.5)

    # two sensor routes into a shared tail
    b_cl = box(ax, (0.26, 0.66), 0.34, 0.15,
               "classical modal\nenergy sensor", _tint(C["blue"]), fontsize=7.5)
    b_nn = box(ax, (0.26, 0.42), 0.34, 0.15,
               "learned MLP\n" + r"$f_1\ldots f_{10}\to\hat p$ / $\hat\alpha$",
               _tint(C["green"]), fontsize=7)
    b_raw = box(ax, (0.63, 0.54), 0.16, 0.14,
                r"raw $\alpha_e$", "#FBF3D9", fontsize=7.5)
    b_tail = box(ax, (0.63, 0.20), 0.33, 0.20,
                 "shared tail\n" + r"clip to $[\alpha_{\min},\alpha_{\max}]$"
                 + "\n" + "+ neighbour smoothing", fc_time, fontsize=6.8)
    b_out = box(ax, (0.26, 0.06), 0.20, 0.10, r"$\alpha_e$ to blend",
                _tint(C["green"]), fontsize=7.5)

    # element -> classical leaves the TOP of the element box and stays left
    # of the MLP box; element -> MLP is a plain horizontal edge-to-edge.
    arrow(ax, top(b_in), left(b_cl), color=C["blue"], lw=1.0, rad=0.30)
    arrow(ax, right(b_in), left(b_nn), color=C["green"], lw=1.0)
    # both sensors converge on the raw-alpha box from its free edges.
    arrow(ax, right(b_cl), (0.71, 0.68), color=C["blue"], lw=1.0, rad=-0.15)
    arrow(ax, (0.60, 0.52), (0.63, 0.60), color=C["green"], lw=1.0, rad=0.15)
    arrow(ax, bottom(b_raw), (0.71, 0.40), lw=1.0)
    arrow(ax, left(b_tail), (0.46, 0.11), lw=1.0, rad=0.25)

    # annotation sits in the open gap left of the tail box, short connector
    # (the old version arced this label all the way across the panel, UNDER
    # both sensor boxes).
    ax.text(0.47, 0.335, "same tail for\nevery method",
            fontsize=6.6, color="#555555", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#cccccc",
                      lw=0.5))
    arrow(ax, (0.55, 0.335), left(b_tail), color="#7a7a7a", lw=0.9,
          ls=(0, (3, 2)))

    style.panel_label(ax, "(b)", loc="upper left",
                      bbox=dict(boxstyle="round,pad=0.15", fc="white",
                                ec="none", alpha=0.7))

    style.savefig(fig, "F01_schematic")


def _tint(hex_color, amount=0.78):
    """Lighten a hex colour towards white for a soft box fill."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    r = int(r + (255 - r) * amount)
    g = int(g + (255 - g) * amount)
    b = int(b + (255 - b) * amount)
    return f"#{r:02X}{g:02X}{b:02X}"


if __name__ == "__main__":
    main()
