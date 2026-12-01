"""TinyViT student backbone that is a drop-in replacement for DA3's DinoV2 backbone.

Output contract (verified against Depth-Anything-3/src/depth_anything_3/model/dinov2/
vision_transformer.py::get_intermediate_layers and model/da3.py):

    feats, aux = backbone(x, cam_token=None, export_feat_layers=[], ref_view_strategy=...)

    x:     [B, S, 3, H, W]   (DA3-normalised images, H and W multiples of 14)
    feats: tuple of 4 pairs (patch_tokens, camera_token)
        patch_tokens: [B, S, (H//14)*(W//14), 2*E]   -- NO cls/camera prefix token
                       first E dims  = "local" stream (teacher: raw, un-normed)
                       last  E dims  = "global" stream (teacher: backbone.norm applied)
        camera_token: [B, S, 2*E]                    -- teacher: raw [local_cls, global_cls]
    aux:   list of [B, S, P, E] tensors, one per entry of export_feat_layers

DA3 consumes it as:
    head(feats, H, W, patch_start_idx=0)  -> uses feats[i][0] for i in 0..3
    cam_dec(feats[-1][1])                 -> camera pose from the LAST level's camera token

E = 1536 for DA3-GIANT (head dim_in 3072), 384 for da3-small, 768 for da3-base.

Student design (cheap on CPU):
    TinyViT-21M (4 stages) -> per-stage 1x1 proj to `neck_dim` -> resize to 14-px patch grid
    -> sum + conv refine -> 4 "levels", each = [local (per-view) block, global (cross-view)
    block on a pooled grid] -> linear heads up to the teacher's 2E token width.
A learnable reference / source camera token per view (mirrors DA3's camera_token) takes
part in attention and is decoded into the 2E camera token.
"""
from __future__ import annotations

import importlib
import math
from typing import Callable, Sequence

import torch
import torch.nn.functional as F
from torch import nn


def import_factory(path: str) -> Callable[..., nn.Module]:
    module_name, function_name = path.split(":")
    return getattr(importlib.import_module(module_name), function_name)


def sincos_2d(h: int, w: int, dim: int, device, dtype) -> torch.Tensor:
    """Fixed 2-D sin/cos position embedding, [h*w, dim]. Resolution agnostic."""
    assert dim % 4 == 0
    gy, gx = torch.meshgrid(
        torch.linspace(0, 1, h, device=device),
        torch.linspace(0, 1, w, device=device),
        indexing="ij",
    )
    omega = 1.0 / (100.0 ** (torch.arange(dim // 4, device=device) / (dim // 4)))
    out = []
    for g in (gx, gy):
        arg = g.reshape(-1, 1) * omega.reshape(1, -1) * math.pi * 2
        out += [arg.sin(), arg.cos()]
    return torch.cat(out, dim=1).to(dtype)


class Block(nn.Module):
    """Pre-norm transformer block using SDPA (flash / mem-efficient on GPU, fast on CPU)."""

    def __init__(self, dim: int, heads: int, mlp_ratio: float = 2.0):
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [N, L, C]
        n, l, c = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(n, l, 3, self.heads, c // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v)
        x = x + self.proj(a.transpose(1, 2).reshape(n, l, c))
        return x + self.mlp(self.norm2(x))


class DA3TinyViTStudent(nn.Module):
    def __init__(
        self,
        encoder: nn.Module,
        stage_channels: Sequence[int] = (192, 384, 576, 576),
        teacher_dim: int = 1536,
        neck_dim: int = 384,
        heads: int = 6,
        mlp_ratio: float = 2.0,
        global_pool: int = 2,
        patch_size: int = 14,
        encoder_res: int = 512,
        num_levels: int = 4,
    ):
        super().__init__()
        self.encoder = encoder
        self.teacher_dim = teacher_dim
        self.neck_dim = neck_dim
        self.patch_size = patch_size
        self.encoder_res = encoder_res
        self.global_pool = global_pool
        self.num_levels = num_levels
        self.config = dict(
            stage_channels=list(stage_channels), teacher_dim=teacher_dim, neck_dim=neck_dim,
            heads=heads, mlp_ratio=mlp_ratio, global_pool=global_pool, patch_size=patch_size,
            encoder_res=encoder_res, num_levels=num_levels,
        )

        d = neck_dim
        self.stage_proj = nn.ModuleList([nn.Conv2d(ch, d, 1) for ch in stage_channels])
        self.fuse = nn.Sequential(
            nn.GroupNorm(32, d), nn.GELU(), nn.Conv2d(d, d, 3, padding=1),
            nn.GroupNorm(32, d), nn.GELU(), nn.Conv2d(d, d, 3, padding=1),
        )
        # [0] = reference view token, [1] = source view token (same convention as DA3).
        self.camera_token = nn.Parameter(torch.randn(1, 2, d) * 0.02)

        self.local_blocks = nn.ModuleList([Block(d, heads, mlp_ratio) for _ in range(num_levels)])
        self.global_blocks = nn.ModuleList([Block(d, heads, mlp_ratio) for _ in range(num_levels)])

        E = teacher_dim
        self.out_local = nn.ModuleList(
            [nn.Sequential(nn.LayerNorm(d), nn.Linear(d, E)) for _ in range(num_levels)])
        self.out_global = nn.ModuleList(
            [nn.Sequential(nn.LayerNorm(d), nn.Linear(d, E)) for _ in range(num_levels)])
        self.out_cam = nn.ModuleList(
            [nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, 2 * E)) for _ in range(num_levels)])
        self._warned_cam = False

    # ------------------------------------------------------------------
    def _encode(self, x: torch.Tensor, ph: int, pw: int) -> torch.Tensor:
        """[N,3,H,W] -> fused neck map [N, d, ph, pw]."""
        if x.shape[-2:] != (self.encoder_res, self.encoder_res):
            x = F.interpolate(x, size=(self.encoder_res, self.encoder_res),
                              mode="bilinear", align_corners=False)
        feats = self.encoder(x)
        fused = 0
        for f, proj in zip(feats, self.stage_proj):
            if f.ndim == 5:  # TinyViTEncoder returns [N,1,C,h,w]
                f = f.flatten(0, 1)
            fused = fused + F.interpolate(proj(f), size=(ph, pw), mode="bilinear",
                                          align_corners=False)
        return fused + self.fuse(fused)

    def _global(self, blk: Block, patches: torch.Tensor, cam: torch.Tensor,
                b: int, s: int, ph: int, pw: int):
        """Cross-view attention over all views on a pooled grid; returns residual-updated
        (patches [b*s, P, d], cam [b*s, 1, d])."""
        d = patches.shape[-1]
        grid = patches.transpose(1, 2).reshape(b * s, d, ph, pw)
        if self.global_pool > 1:
            pooled = F.avg_pool2d(grid, self.global_pool, ceil_mode=True)
        else:
            pooled = grid
        qh, qw = pooled.shape[-2:]
        tok = torch.cat([cam, pooled.flatten(2).transpose(1, 2)], dim=1)  # [bs, 1+Q, d]
        n = tok.shape[1]
        out = blk(tok.reshape(b, s * n, d)).reshape(b * s, n, d)
        delta = out - tok
        dcam, dpatch = delta[:, :1], delta[:, 1:]
        if self.global_pool > 1:
            dpatch = dpatch.transpose(1, 2).reshape(b * s, d, qh, qw)
            dpatch = F.interpolate(dpatch, size=(ph, pw), mode="bilinear", align_corners=False)
            dpatch = dpatch.flatten(2).transpose(1, 2)
        return patches + dpatch, cam + dcam

    def forward(self, x: torch.Tensor, cam_token: torch.Tensor | None = None,
                export_feat_layers: list[int] | None = None, **kwargs):
        if x.ndim == 4:
            x = x.unsqueeze(1)
        b, s, _, h, w = x.shape
        ph, pw = h // self.patch_size, w // self.patch_size
        if cam_token is not None and not self._warned_cam:
            print("[DA3TinyViTStudent] cam_token (GT-pose conditioning) is not supported; ignoring.")
            self._warned_cam = True

        neck = self._encode(x.reshape(b * s, *x.shape[2:]), ph, pw)        # [bs, d, ph, pw]
        d = neck.shape[1]
        patches = neck.flatten(2).transpose(1, 2)                            # [bs, P, d]
        patches = patches + sincos_2d(ph, pw, d, patches.device, patches.dtype)[None]

        # Reference token for view 0, source token for views 1..S-1 (as in DA3).
        cam = torch.cat([self.camera_token[:, :1].expand(b, 1, d),
                         self.camera_token[:, 1:].expand(b, s - 1, d)], dim=1)
        cam = cam.reshape(b * s, 1, d).to(patches.dtype)

        outputs, last_global = [], None
        for lvl in range(self.num_levels):
            tok = self.local_blocks[lvl](torch.cat([cam, patches], dim=1))
            cam, patches = tok[:, :1], tok[:, 1:]
            local_p, local_c = patches, cam
            patches, cam = self._global(self.global_blocks[lvl], patches, cam, b, s, ph, pw)

            lp = self.out_local[lvl](local_p)                                # [bs, P, E]
            gp = self.out_global[lvl](patches)                               # [bs, P, E]
            patch_tokens = torch.cat([lp, gp], dim=-1).reshape(b, s, ph * pw, -1)
            cam_out = self.out_cam[lvl](torch.cat([local_c, cam], dim=-1)).reshape(b, s, -1)
            # fp32 like the teacher (its outputs pass through autocast's fp32 LayerNorm);
            # DA3 runs the head with autocast disabled, so bf16 here would crash the convs.
            outputs.append((patch_tokens.float(), cam_out.float()))
            last_global = gp.reshape(b, s, ph * pw, -1)

        aux = [last_global for _ in (export_feat_layers or [])]
        return tuple(outputs), aux


def build_student(teacher_dim: int = 1536, pretrained_encoder: bool = True,
                  encoder_factory: str = "student_models.tinyvit_encoder:build_tinyvit_encoder",
                  **cfg) -> DA3TinyViTStudent:
    encoder = import_factory(encoder_factory)(pretrained=pretrained_encoder)
    stage_channels = cfg.pop("stage_channels", getattr(encoder, "out_channels", (192, 384, 576, 576)))
    return DA3TinyViTStudent(encoder, stage_channels=stage_channels, teacher_dim=teacher_dim, **cfg)


def load_student_checkpoint(path: str, map_location="cpu") -> tuple[DA3TinyViTStudent, dict]:
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    cfg = dict(ckpt["student_config"])
    teacher_dim = cfg.pop("teacher_dim")
    student = build_student(teacher_dim=teacher_dim, pretrained_encoder=False,
                            encoder_factory=ckpt.get("encoder_factory",
                                                     "student_models.tinyvit_encoder:build_tinyvit_encoder"),
                            **cfg)
    student.load_state_dict(ckpt["student"], strict=True)
    return student, ckpt
