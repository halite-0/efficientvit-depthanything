"""
Depth accuracy metrics: AbsRel, RMSE and delta1.
"""

from __future__ import annotations

import torch

ALIGNMENTS = ("none", "median")


def median_scale(pred: torch.Tensor, gt: torch.Tensor, valid: torch.Tensor) -> float:
    """
    Return the factor that makes pred's median match gt's over valid pixels.
    """
    return (gt[valid].median() / pred[valid].median().clamp(min=1e-6)).item()


def image_metrics(
    pred: torch.Tensor,
    gt: torch.Tensor,
    valid: torch.Tensor,
    align: str = "median",
) -> dict[str, float]:
    """
    Score one image. All inputs are [H, W], and gt is z-depth in meters.

    align="none" scores the raw prediction. align="median" first rescales each
    image to match the ground-truth median, so it ignores errors in overall
    scale. Average the results over images so each image counts equally.
    """
    if align not in ALIGNMENTS:
        raise ValueError(f"align must be one of {ALIGNMENTS}, got {align!r}")
    if not valid.any():
        raise ValueError("The image has no valid depth")
    scale = median_scale(pred, gt, valid) if align == "median" else 1.0
    p = (pred[valid] * scale).clamp(min=1e-6)
    g = gt[valid]
    ratio = torch.maximum(p / g, g / p)
    return {
        "abs_rel": ((p - g).abs() / g).mean().item(),
        "rmse": (p - g).square().mean().sqrt().item(),
        "delta1": (ratio < 1.25).float().mean().item(),
    }
