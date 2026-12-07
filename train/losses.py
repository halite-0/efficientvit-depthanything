"""Stage-1 feature distillation loss, identical for every student.

Per DA3 output layer l (4 layers), with s = student, t = teacher, LN = the frozen LayerNorm of DA3's depth head (`net.head.norm`):
    RMSE( LN(s_patch), LN(t_patch) )  +  cos_weight * (1 - cos( LN(s_patch), LN(t_patch) ))  +  cam_weight * RMSE( s_cam, t_cam )
summed over the 4 layers. Tokens are compared after LN because that is the form the depth head reads them in (it also removes per-layer
scale differences), the cosine term matches the direction of every token, and the camera token (what the pose head reads) is compared raw.
RMSE = sqrt(MSE + eps); eps keeps the gradient finite when the error is ~0.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def feature_loss(s_feats, t_feats, head_norm: nn.Module, cos_weight: float = 1.0, cam_weight: float = 1.0, eps: float = 1e-8):
    """s_feats / t_feats: 4 x (patch [B,S,N,C], cam [B,S,C]). Returns (loss, stats dict of floats for logging)."""
    assert len(s_feats) == len(t_feats), (len(s_feats), len(t_feats))
    total, stats = 0.0, {}
    for i, ((sp, sc), (tp, tc)) in enumerate(zip(s_feats, t_feats)):
        sn, tn = head_norm(sp.float()), head_norm(tp.float())
        rmse_p = (F.mse_loss(sn, tn) + eps).sqrt()
        cos = F.cosine_similarity(sn, tn, dim=-1).mean()
        rmse_c = (F.mse_loss(sc.float(), tc.float()) + eps).sqrt()
        total = total + rmse_p + cos_weight * (1.0 - cos) + cam_weight * rmse_c
        stats[f"L{i}/rmse"], stats[f"L{i}/cos"], stats[f"L{i}/cam_rmse"] = rmse_p.item(), cos.item(), rmse_c.item()
    return total, stats


# ---------------------------------------------------------------- stage B (optional depth fine-tuning) --
def silog_loss(pred: torch.Tensor, target: torch.Tensor, lam: float = 0.85) -> torch.Tensor:
    """Scale-invariant log loss per scene over all its views (keeps multi-view consistency). pred / target: [B, S, H, W], positive.
    (Same definition as the TinyViT branch's kd_utils.silog_loss.)"""
    d = torch.log(pred.float().clamp_min(1e-6)) - torch.log(target.float().clamp_min(1e-6))
    d = d.flatten(1)
    var = d.pow(2).mean(1) - lam * d.mean(1).pow(2)
    return torch.sqrt(var.clamp_min(1e-8)).mean()


def grad_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Edge-aware term on log depth: matches the horizontal / vertical gradients of the (mean-centred) log depth, which sharpens boundaries."""
    lp = torch.log(pred.float().clamp_min(1e-6))
    lt = torch.log(target.float().clamp_min(1e-6))
    lp = lp - lp.flatten(-2).mean(-1)[..., None, None]
    lt = lt - lt.flatten(-2).mean(-1)[..., None, None]
    gx = (lp[..., :, 1:] - lp[..., :, :-1]) - (lt[..., :, 1:] - lt[..., :, :-1])
    gy = (lp[..., 1:, :] - lp[..., :-1, :]) - (lt[..., 1:, :] - lt[..., :-1, :])
    return gx.abs().mean() + gy.abs().mean()


def depth_loss(s_depth: torch.Tensor, t_depth: torch.Tensor, silog_weight: float = 1.0, grad_weight: float = 0.5):
    """Stage-B depth terms: silog_weight * SILog + grad_weight * gradient matching, student depth vs teacher depth ([B, S, H, W])."""
    sl, gl = silog_loss(s_depth, t_depth), grad_loss(s_depth, t_depth)
    return silog_weight * sl + grad_weight * gl, {"depth/silog": sl.item(), "depth/grad": gl.item()}
