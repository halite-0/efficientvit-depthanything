"""The frozen DA3 teacher, as the training loop needs it. All students are distilled from the same teacher (default DA3-GIANT).

DA3 = backbone (4 intermediate layers -> patch tokens + camera token) + frozen depth head. The student replaces the backbone only.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Depth-Anything-3" / "src"))   # vendored DA3, never edited

REF_VIEW = "first"   # view 0 is always the reference view, for the teacher AND the student (no reordering of views)


def load_teacher(model_id: str = "depth-anything/DA3-GIANT", device="cpu", random_weights: str | None = None) -> nn.Module:
    """The DA3 network (backbone + heads), eval mode, frozen. random_weights='da3-small' builds a random small net (tests only, no download)."""
    from depth_anything_3.api import DepthAnything3
    api = DepthAnything3(model_name=random_weights) if random_weights else DepthAnything3.from_pretrained(model_id)
    net = api.model.to(device).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def backbone_spec(net: nn.Module) -> tuple[int, int]:
    """(token width of the backbone outputs, number of output layers) = (3072, 4) for DA3-GIANT."""
    bb = net.backbone
    return bb.pretrained.embed_dim * (2 if bb.cat_token else 1), len(bb.out_layers)


@torch.no_grad()
def features(net: nn.Module, x: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """x [B,S,3,H,W] -> 4 x (patch tokens [B,S,N,C], camera token [B,S,C]), fp32. The S views are processed together (cross-view attention on)."""
    feats, _ = net.backbone(x, cam_token=None, export_feat_layers=[], ref_view_strategy=REF_VIEW)
    return [(p.float(), c.float()) for p, c in feats]


class Fp32Backbone(nn.Module):
    """Wraps a student so its outputs are fp32: DA3 runs its heads with autocast off, so bf16 student outputs would crash the head."""

    def __init__(self, student: nn.Module):
        super().__init__()
        self.student = student

    def forward(self, x, *a, **kw):
        feats, aux = self.student(x, *a, **kw)
        return tuple((p.float(), c.float()) for p, c in feats), aux


@torch.no_grad()
def depth(net: nn.Module, x: torch.Tensor, backbone: nn.Module | None = None) -> torch.Tensor:
    """Depth [B,S,H,W] from the full DA3 net; with `backbone`, that module (a student, via Fp32Backbone) replaces the teacher's backbone."""
    orig = net.backbone
    if backbone is not None:
        net.backbone = backbone
    try:
        return net(x, None, None, [], False, False, REF_VIEW)["depth"].float()
    finally:
        net.backbone = orig


# ---------------------------------------------------------------- stage B helpers (depth through the frozen head) --
def make_head_depth_only(head):
    """Patch a DualDPT head in place to skip the ray (aux) branch (copied from the TinyViT branch's kd_utils.make_head_depth_only).

    The main depth branch is independent of the aux branch, so depth/conf are identical;
    the output just has no "ray"/"ray_conf" keys (DA3Net only reads them when present).
    """
    import types

    def _fuse(self, feats):
        l1, l2, l3, l4 = feats
        l1, l2, l3, l4 = (self.scratch.layer1_rn(l1), self.scratch.layer2_rn(l2),
                          self.scratch.layer3_rn(l3), self.scratch.layer4_rn(l4))
        out = self.scratch.refinenet4(l4, size=l3.shape[2:])
        out = self.scratch.refinenet3(out, l3, size=l2.shape[2:])
        out = self.scratch.refinenet2(out, l2, size=l1.shape[2:])
        out = self.scratch.refinenet1(out, l1)
        return self.scratch.output_conv1(out), []

    def _forward_impl(self, feats, H, W, patch_start_idx):
        B, _, C = feats[0].shape
        ph, pw = H // self.patch_size, W // self.patch_size
        resized = []
        for stage_idx, take_idx in enumerate(self.intermediate_layer_idx):
            x = self.norm(feats[take_idx][:, patch_start_idx:])
            x = x.permute(0, 2, 1).reshape(B, C, ph, pw)
            x = self.projects[stage_idx](x)
            if self.pos_embed:
                x = self._add_pos_embed(x, W, H)
            resized.append(self.resize_layers[stage_idx](x))
        fused, _ = self._fuse(resized)
        from depth_anything_3.model.dualdpt import custom_interpolate
        fused = custom_interpolate(fused, (int(ph * self.patch_size / self.down_ratio),
                                           int(pw * self.patch_size / self.down_ratio)),
                                   mode="bilinear", align_corners=True)
        if self.pos_embed:
            fused = self._add_pos_embed(fused, W, H)
        fmap = self.scratch.output_conv2(fused).permute(0, 2, 3, 1)
        return {self.head_main: self._apply_activation_single(fmap[..., :-1], self.activation).squeeze(-1),
                f"{self.head_main}_conf": self._apply_activation_single(fmap[..., -1], self.conf_activation)}

    head._fuse = types.MethodType(_fuse, head)
    head._forward_impl = types.MethodType(_forward_impl, head)
    return head



def make_head_fast(head, bf16: bool = True, channels_last: bool = True, compile: bool = False):
    """Depth-only head for inference with two independent options (both on by default). Patches `head` in place.

    bf16: run the head under bf16 autocast. channels_last: channels-last conv weights and activations.
    compile: torch.compile the head in place (needs a C++ compiler; the first call per input shape takes 10-40 s to compile).

    The last 1x1 conv and the output activations stay in fp32: depth is exp(logit), so bf16 there would cost precision.
    The head turns autocast on itself, so it also applies when the caller (head_depth, DA3Net) has it off.
    """
    import types
    from depth_anything_3.model.dualdpt import create_uv_grid, custom_interpolate, position_grid_to_embed

    def _add_pos_embed(self, x, W, H, ratio=0.1):
        # built in fp32 (a bf16 coordinate grid is too coarse), then cast; broadcasts over the batch
        _, C, h, w = x.shape
        pe = create_uv_grid(w, h, aspect_ratio=W / H, dtype=torch.float32, device=x.device)
        pe = position_grid_to_embed(pe, C) * ratio
        pe = pe.permute(2, 0, 1)[None].to(x.dtype)
        return x + (pe if channels_last else pe.contiguous())   # same layout as x

    def _forward_impl(self, feats, H, W, patch_start_idx):
        B, _, C = feats[0].shape
        ph, pw = H // self.patch_size, W // self.patch_size
        with torch.autocast(device_type=feats[0].device.type, dtype=torch.bfloat16, enabled=bf16):
            resized = []
            for stage_idx, take_idx in enumerate(self.intermediate_layer_idx):
                x = self.norm(feats[take_idx][:, patch_start_idx:])
                x = x.reshape(B, ph, pw, C).permute(0, 3, 1, 2).contiguous(
                    memory_format=torch.channels_last if channels_last else torch.contiguous_format)
                x = self.projects[stage_idx](x)
                if self.pos_embed:
                    x = self._add_pos_embed(x, W, H)
                resized.append(self.resize_layers[stage_idx](x))
            fused, _ = self._fuse(resized)
            fused = custom_interpolate(fused, (int(ph * self.patch_size / self.down_ratio),
                                               int(pw * self.patch_size / self.down_ratio)),
                                       mode="bilinear", align_corners=True)
            if self.pos_embed:
                fused = self._add_pos_embed(fused, W, H)
            hidden = self.scratch.output_conv2[:-1](fused)
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            fmap = self.scratch.output_conv2[-1](hidden.float()).permute(0, 2, 3, 1)
            return {self.head_main: self._apply_activation_single(fmap[..., :-1], self.activation).squeeze(-1),
                    f"{self.head_main}_conf": self._apply_activation_single(fmap[..., -1], self.conf_activation)}

    make_head_depth_only(head)          # same fusion without the ray branch
    head.to(memory_format=torch.channels_last if channels_last else torch.contiguous_format)
    head._add_pos_embed = types.MethodType(_add_pos_embed, head)
    head._forward_impl = types.MethodType(_forward_impl, head)
    if compile:
        head.compile()                  # in place, so callers that ignore the return value still get it
    return head


def head_depth(net: nn.Module, feats, H: int, W: int) -> torch.Tensor:
    """Depth [B, S, H, W] from DA3's frozen depth head on 4 x (patch, camera) features. Gradients flow back into `feats`.
    Like DA3's own forward, the head runs with autocast off (fp32)."""
    with torch.autocast(device_type=feats[0][0].device.type, enabled=False):
        return net.head([(p.float(), c.float()) for p, c in feats], H, W, patch_start_idx=0)["depth"].float()
