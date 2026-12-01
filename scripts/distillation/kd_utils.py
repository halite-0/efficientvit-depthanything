"""Shared helpers for online DA3 -> TinyViT distillation and evaluation."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
for p in (SCRIPT_DIR, REPO_ROOT, REPO_ROOT / "Depth-Anything-3" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

REF_VIEW_STRATEGY = "first"  # student always treats view 0 as reference; make teacher match.


# ---------------------------------------------------------------------------
# Teacher
# ---------------------------------------------------------------------------

def load_teacher(model_id: str, device):
    from depth_anything_3.api import DepthAnything3
    api = DepthAnything3.from_pretrained(model_id).to(device).eval()
    for p in api.model.parameters():
        p.requires_grad_(False)
    return api


def teacher_dim(net) -> int:
    return int(net.backbone.pretrained.embed_dim)


class BackboneTap:
    """Forward hook that captures DA3 backbone output (feats, aux)."""

    def __init__(self, net):
        self.feats = None
        self.handle = net.backbone.register_forward_hook(self._hook)

    def _hook(self, _m, _i, out):
        self.feats = out[0]

    def remove(self):
        self.handle.remove()


def amp_dtype():
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


@torch.no_grad()
def run_teacher(net, tap: BackboneTap, images: torch.Tensor):
    """Returns (feats, out) where feats = 4x(patch_tokens, cam_token) and out has
    depth [B,S,H,W], depth_conf, extrinsics, intrinsics. Mirrors api.forward()."""
    dev = images.device.type
    with torch.autocast(device_type=dev, dtype=amp_dtype(), enabled=(dev == "cuda")):
        out = net(images, None, None, [], False, False, REF_VIEW_STRATEGY)
    feats = tuple((t.float(), c.float()) for t, c in tap.feats)
    return feats, out


def run_student_heads(net, feats, H: int, W: int, with_camera: bool = True):
    """Run the (frozen) DA3 depth head + camera decoder on student features.
    Gradients flow back into the student features."""
    out = net.head(feats, H, W, patch_start_idx=0)
    pose_enc = net.cam_dec(feats[-1][1]) if (with_camera and net.cam_dec is not None) else None
    return out, pose_enc


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------

def token_loss(s: torch.Tensor, t: torch.Tensor, head_norm) -> torch.Tensor:
    """Compare tokens in the space the DA3 head actually sees (after head.norm)."""
    sn = head_norm(s.float())
    tn = head_norm(t.float())
    mse = F.mse_loss(sn, tn)
    cos = 1.0 - F.cosine_similarity(sn, tn, dim=-1).mean()
    return mse + cos


def relative_mse(s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(s.float(), t.float()) / (t.float().pow(2).mean() + 1e-6)


def silog_loss(pred: torch.Tensor, target: torch.Tensor, lam: float = 0.85) -> torch.Tensor:
    """Scale-invariant log loss, computed per scene over all views (keeps multi-view
    consistency). pred/target: [B,S,H,W] positive."""
    d = torch.log(pred.float().clamp_min(1e-6)) - torch.log(target.float().clamp_min(1e-6))
    d = d.flatten(1)
    var = d.pow(2).mean(1) - lam * d.mean(1).pow(2)
    return torch.sqrt(var.clamp_min(1e-8)).mean()


def grad_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Edge-aware term on log depth (sharpens boundaries)."""
    lp = torch.log(pred.float().clamp_min(1e-6))
    lt = torch.log(target.float().clamp_min(1e-6))
    lp = lp - lp.flatten(-2).mean(-1)[..., None, None]
    lt = lt - lt.flatten(-2).mean(-1)[..., None, None]
    gx = (lp[..., :, 1:] - lp[..., :, :-1]) - (lt[..., :, 1:] - lt[..., :, :-1])
    gy = (lp[..., 1:, :] - lp[..., :-1, :]) - (lt[..., 1:, :] - lt[..., :-1, :])
    return gx.abs().mean() + gy.abs().mean()


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

@torch.no_grad()
def depth_metrics(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None,
                  per_view: bool = False) -> dict:
    """Median-scale-aligned AbsRel / delta1 / RMSE. pred/target [S,H,W] (one scene).
    One scale for the whole scene by default (multi-view consistent depth)."""
    pred, target = pred.float(), target.float()
    if mask is None:
        mask = torch.isfinite(target) & (target > 0)
    mask = mask & torch.isfinite(pred) & (pred > 0)
    if mask.sum() < 10:
        return {}
    if per_view:
        scaled = pred.clone()
        for i in range(pred.shape[0]):
            m = mask[i]
            if m.sum() > 10:
                scaled[i] = pred[i] * (target[i][m].median() / pred[i][m].median())
        pred = scaled
    else:
        pred = pred * (target[mask].median() / pred[mask].median())
    p, t = pred[mask], target[mask]
    ratio = torch.maximum(p / t, t / p)
    return {
        "abs_rel": float(((p - t).abs() / t).mean()),
        "delta1": float((ratio < 1.25).float().mean()),
        "rmse": float(torch.sqrt(((p - t) ** 2).mean())),
    }


@torch.no_grad()
def rotation_error_deg(ext_a: torch.Tensor, ext_b: torch.Tensor) -> float:
    """Mean relative-rotation error (deg) between two sets of w2c extrinsics [S,3|4,4],
    measured on relative poses w.r.t. view 0 (so gauge freedom does not matter)."""
    Ra, Rb = ext_a[..., :3, :3].float(), ext_b[..., :3, :3].float()
    rel_a = Ra @ Ra[:1].transpose(-1, -2)
    rel_b = Rb @ Rb[:1].transpose(-1, -2)
    R = rel_a @ rel_b.transpose(-1, -2)
    cos = ((R.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)
    if cos.numel() <= 1:
        return 0.0
    return float(torch.rad2deg(torch.acos(cos[1:])).mean())


def count_params(m) -> int:
    return sum(p.numel() for p in m.parameters())
