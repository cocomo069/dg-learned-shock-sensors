#!/usr/bin/env python3
"""
check_clip.py: the clipping gate (figure QA).

Fails the build (non-zero exit) if any generated figure PNG has dark ink on its
outermost border rows or columns, which means a label, tick or annotation was
clipped at the canvas edge.  Prints ``clipped figures: 0`` on success.

Rule: 0 clipped figures.  Fixes, in order:
shorten the label -> raise the y-limit headroom -> move the label ->
increase savefig pad_inches.

Usage:
  python figures/scripts/check_clip.py                 # scan figures/
  python figures/scripts/check_clip.py path/to/dir     # scan a different directory
  python figures/scripts/check_clip.py --border 3 --thresh 60
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DIR = os.path.normpath(os.path.join(HERE, ".."))


def _load_gray(path):
    """Return an (H, W) uint8 grayscale array, compositing over white."""
    try:
        from PIL import Image
        im = Image.open(path).convert("RGBA")
        arr = np.asarray(im).astype(float)
        rgb, alpha = arr[..., :3], arr[..., 3:4] / 255.0
        rgb = rgb * alpha + 255.0 * (1.0 - alpha)     # composite over white
        gray = rgb @ np.array([0.299, 0.587, 0.114])
        return gray.astype(np.uint8)
    except ImportError:
        import matplotlib.image as mpimg
        arr = mpimg.imread(path)
        if arr.dtype != np.uint8:
            arr = (arr * 255).astype(np.uint8)
        if arr.ndim == 2:
            return arr
        if arr.shape[2] == 4:
            rgb = arr[..., :3].astype(float)
            alpha = arr[..., 3:4].astype(float) / 255.0
            rgb = rgb * alpha + 255.0 * (1.0 - alpha)
        else:
            rgb = arr[..., :3].astype(float)
        return (rgb @ np.array([0.299, 0.587, 0.114])).astype(np.uint8)


def clipped_edges(path, border=2, thresh=80, frac=0.002):
    """
    Return the list of edges ('top','bottom','left','right') that carry dark
    ink.  ``thresh`` is the grayscale value below which a pixel counts as ink
    (0 = black, 255 = white).  ``frac`` is the minimum fraction of dark pixels
    on an edge band to count as a genuine clip (ignores a stray antialiased
    pixel).
    """
    g = _load_gray(path)
    h, w = g.shape
    b = max(1, border)
    hits = []
    bands = {
        "top": g[:b, :],
        "bottom": g[h - b:, :],
        "left": g[:, :b],
        "right": g[:, w - b:],
    }
    for edge, band in bands.items():
        dark = np.count_nonzero(band < thresh)
        if dark > max(1, int(frac * band.size)):
            hits.append((edge, dark))
    return hits


def main(argv=None):
    ap = argparse.ArgumentParser(description="Figure clipping gate.")
    ap.add_argument("directory", nargs="?", default=DEFAULT_DIR)
    ap.add_argument("--border", type=int, default=2,
                    help="edge band thickness in pixels (default 2)")
    ap.add_argument("--thresh", type=int, default=80,
                    help="grayscale ink threshold 0-255 (default 80)")
    ap.add_argument("--frac", type=float, default=0.002,
                    help="min dark fraction on an edge to flag (default 0.002)")
    args = ap.parse_args(argv)

    patterns = [os.path.join(args.directory, "F*.png"),
                os.path.join(args.directory, "fig*.png")]
    files = sorted({p for pat in patterns for p in glob.glob(pat)})
    if not files:
        print(f"no figures found in {args.directory} "
              f"(run the figure scripts first)")
        return 0

    clipped = []
    for p in files:
        hits = clipped_edges(p, border=args.border, thresh=args.thresh,
                             frac=args.frac)
        if hits:
            clipped.append((p, hits))

    for p, hits in clipped:
        detail = ", ".join(f"{edge}:{n}px" for edge, n in hits)
        print(f"CLIPPED  {os.path.basename(p)}  [{detail}]", file=sys.stderr)

    print(f"clipped figures: {len(clipped)}")
    return 1 if clipped else 0


if __name__ == "__main__":
    sys.exit(main())
