"""Teacher wrapper and RepViT student for DA3 backbone distillation.

Backbone interface (verified in DA3 source, vision_transformer.get_intermediate_layers):
    backbone(x[B,S,3,H,W], cam_token=None, export_feat_layers=[], ref_view_strategy=..)
        -> (feats, aux_feats)
    feats   = tuple of 4 pairs (patch_tokens[B,S,N,C], cam_token[B,S,C]),  N=(H/14)*(W/14), C=2*embed_dim
    The DPT head reads patch_tokens of all 4; the camera head reads feats[-1][1].
The student reproduces exactly that, processing every view independently (monocular).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

PATCH = 14


# ------------------------------------------------------------------ teacher --

def load_da3(model_id: str = "depth-anything/DA3-LARGE", device="cpu", random_weights: bool = False,
             model_name: str = "da3-large"):
    """Returns the DepthAnything3Net (`api.model`), eval mode, frozen. `random_weights` is for tests only."""
    from depth_anything_3.api import DepthAnything3
    api = DepthAnything3(model_name=model_name) if random_weights else DepthAnything3.from_pretrained(model_id)
    net = api.model.to(device).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def backbone_spec(net) -> dict:
    bb = net.backbone
    return dict(out_dim=bb.pretrained.embed_dim * (2 if bb.cat_token else 1), n_layers=len(bb.out_layers))


@torch.no_grad()
def teacher_features(net, x: torch.Tensor):
    """x: (B,3,H,W) -> list of 4 (patch[B,N,C], cam[B,C]); each image treated as a 1-view scene."""
    feats, _ = net.backbone(x[:, None], cam_token=None, export_feat_layers=[])
    return [(p[:, 0], c[:, 0]) for p, c in feats]


# ------------------------------------------------------------------ student --

class DWBlock(nn.Module):
    """ConvNeXt-ish residual block on a (B,D,h,w) map: dw3x3 -> LN -> MLP."""

    def __init__(self, d: int, mult: int = 2):
        super().__init__()
        self.dw = nn.Conv2d(d, d, 3, padding=1, groups=d)
        self.norm = nn.GroupNorm(1, d)
        self.pw1, self.pw2 = nn.Conv2d(d, d * mult, 1), nn.Conv2d(d * mult, d, 1)

    def forward(self, x):
        return x + self.pw2(F.gelu(self.pw1(self.norm(self.dw(x)))))


class RepViTStudent(nn.Module):
    """RepViT trunk + adapter that emits DA3-backbone-shaped features.

    RepViT strides 8/16/32 maps are projected to `dim`, resampled (bilinear) to the DA3 token grid
    (H/14, W/14) -- needed because 14 does not divide RepViT's strides -- summed, refined by a small
    conv neck, then projected per output layer to `out_dim` (=2*embed_dim for cat_token models).
    Token 0 (camera/cls) comes from global-pooled features through a small MLP per layer.
    """

    def __init__(self, out_dim: int, n_layers: int = 4, name: str = "repvit_m1_5", pretrained: bool = True,
                 dim: int = 256, neck_blocks: int = 2):
        super().__init__()
        import timm
        self.trunk = timm.create_model(name, pretrained=pretrained, features_only=True, out_indices=(1, 2, 3))
        chs = self.trunk.feature_info.channels()
        self.lateral = nn.ModuleList(nn.Conv2d(c, dim, 1) for c in chs)
        self.neck = nn.Sequential(*[DWBlock(dim) for _ in range(neck_blocks)])
        self.patch_proj = nn.ModuleList(nn.Linear(dim, out_dim) for _ in range(n_layers))
        self.cam_mlp = nn.ModuleList(
            nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, out_dim)) for _ in range(n_layers))
        self.out_dim, self.n_layers = out_dim, n_layers

    def encode(self, x):  # (B,3,H,W) -> list of (patch[B,N,C], cam[B,C])
        H, W = x.shape[-2:]
        assert H % PATCH == 0 and W % PATCH == 0, f"input {H}x{W} must be a multiple of {PATCH}"
        gh, gw = H // PATCH, W // PATCH
        fmaps = self.trunk(x)
        fused = sum(F.interpolate(l(f), size=(gh, gw), mode="bilinear", align_corners=False)
                    for l, f in zip(self.lateral, fmaps))
        fused = self.neck(fused)                                   # (B,dim,gh,gw)
        tok = fused.flatten(2).transpose(1, 2)                     # (B,N,dim)
        g = tok.mean(1)                                            # (B,dim)
        return [(self.patch_proj[i](tok), self.cam_mlp[i](g)) for i in range(self.n_layers)]

    def forward(self, x, cam_token=None, export_feat_layers=None, ref_view_strategy=None, **kw):
        """Drop-in for DA3's backbone: x (B,S,3,H,W); views are folded into the batch (no cross-view mixing)."""
        B, S = x.shape[:2]
        outs = self.encode(x.flatten(0, 1))
        feats = tuple((p.view(B, S, *p.shape[1:]), c.view(B, S, -1)) for p, c in outs)
        return feats, []

    def reparameterize(self):
        """Fuse RepViT's training-time branches into plain convs (do this before CPU timing/export)."""
        from timm.utils import reparameterize_model
        self.trunk = reparameterize_model(self.trunk)
        return self


class BackboneIdentityWrapper(nn.Module):
    """Wraps the teacher backbone in the student interface (used by the interface test)."""

    def __init__(self, backbone):
        super().__init__()
        self.inner = backbone

    def forward(self, x, **kw):
        return self.inner(x, **kw)


@torch.no_grad()
def depth_agreement(net, student, x: torch.Tensor) -> dict:
    """Plug `student` into the frozen DA3 net (head/cam_dec unchanged) and compare depth to the teacher's.

    x: (B,3,H,W). Returns AbsRel and delta1 of student depth vs teacher depth. Training-set sanity signal only.
    """
    original = net.backbone
    x5 = x[:, None]
    ref = net(x5, None, None, [], False, False, "saddle_balanced")["depth"].float()
    net.backbone = student
    try:
        out = net(x5, None, None, [], False, False, "saddle_balanced")["depth"].float()
    finally:
        net.backbone = original
    m = ref > 0
    r, p = ref[m], out[m].clamp(min=1e-6)
    absrel = ((p - r).abs() / r).mean().item()
    delta1 = (torch.maximum(p / r, r / p) < 1.25).float().mean().item()
    return dict(absrel=absrel, delta1=delta1)
