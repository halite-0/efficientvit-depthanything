"""Depth / error colormaps for the demo: the same blue depth colours as evaluation/evaluate.py and deliverables/.

Depth: light blue (near) -> dark navy (far); lightness changes monotonically, so it reads in
grayscale. Range per image = 2nd-98th percentile of that image's GT depth, shared by GT, DA3
and the student. Error: white (0%) -> dark brown (>= 20%), same range everywhere.
Invalid pixels: gray #9c9c9c.
"""
from __future__ import annotations

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize

DEPTH_CMAP = LinearSegmentedColormap.from_list(
    "depth", ["#f3f9ff", "#9dc8f7", "#338ced", "#1757ac", "#071f42"])
ERROR_CMAP = LinearSegmentedColormap.from_list(
    "error", ["#ffffff", "#fbc4a4", "#f47230", "#a83c0b", "#481803"])
INVALID_RGB = (0x9c, 0x9c, 0x9c)
ERROR_MAX_PCT = 20.0
for _c in (DEPTH_CMAP, ERROR_CMAP):
    _c.set_bad("#9c9c9c")
    _c.set_under(_c(0.0))
    _c.set_over(_c(1.0))


def depth_range(gt: np.ndarray, valid: np.ndarray) -> tuple[float, float]:
    if valid.sum() < 10:
        return 0.0, 1.0
    lo, hi = np.percentile(gt[valid], [2, 98])
    return float(lo), float(max(hi, lo + 1e-6))


def median_scale(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Per-image median scaling of a relative depth map to GT."""
    if valid.sum() < 10:
        return pred
    return pred * (np.median(gt[valid]) / np.median(pred[valid]))


def colorize_depth(depth: np.ndarray, lo: float, hi: float, valid: np.ndarray | None = None) -> np.ndarray:
    """-> uint8 [H,W,3], same pixel size as the input (no figure, no resampling)."""
    rgb = (DEPTH_CMAP(Normalize(lo, hi, clip=False)(depth))[..., :3] * 255).astype(np.uint8)
    if valid is not None:
        rgb[~valid] = INVALID_RGB
    return rgb


def colorize_error(err_pct: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    rgb = (ERROR_CMAP(Normalize(0, ERROR_MAX_PCT, clip=True)(err_pct))[..., :3] * 255).astype(np.uint8)
    if valid is not None:
        rgb[~valid] = INVALID_RGB
    return rgb
