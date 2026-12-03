"""Depth-only DualDPT head (skips the ray/aux branch; depth output identical). Copied from the tinyvit branch's
scripts/distillation/kd_utils.py:make_head_depth_only so the CPU latency of all students is measured with the same head."""
from __future__ import annotations


def make_head_depth_only(head):
    """Patch a DualDPT head in place to skip the ray (aux) branch.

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

