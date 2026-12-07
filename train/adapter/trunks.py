"""Interchangeable student trunks for the DA3 student (see train/adapter/student.py).

Every trunk is a single-image backbone with the same interface:

    trunk(x [N, 3, R, R]) -> list of 4 feature maps [N, C_i, h_i, w_i] at strides 4/8/16/32
    trunk.out_channels    -> [C_1, C_2, C_3, C_4]

R is the trunk's own input size (`TRUNKS[name]["res"]`); the student resizes its 700x700 input to R
and the adapter resizes the 4 maps onto DA3's patch grid, so the rest of the pipeline never sees R.

    from train.adapter.student import build_student
    student = build_student(trunk="fastvit_sa24", teacher_dim=1536)
"""
from __future__ import annotations

import importlib

import torch
from torch import nn

# name -> how to build it and the trunk input resolution.
# timm tags: the ImageNet-1k checkpoint of each family (distilled where the family publishes one).
TRUNKS = {
    "tinyvit_21m": dict(timm="tiny_vit_21m_512.dist_in22k_ft_in1k", res=512),         # ImageNet-22k distilled, fine-tuned on 1k at 512
    "repvit_m2_3": dict(timm="repvit_m2_3.dist_450e_in1k", res=700),
    "fastvit_sa24": dict(timm="fastvit_sa24.apple_dist_in1k", res=700),
    "efficientvit_b2": dict(timm="efficientvit_b2.r288_in1k", res=700),  # MIT Han Lab, not efficientvit_m*
}


class TimmTrunk(nn.Module):
    """A timm backbone in `features_only` mode, returning its 4 stages at strides 4/8/16/32."""

    def __init__(self, name: str, pretrained: bool = True):
        super().__init__()
        import timm
        self.name = name
        self.model = timm.create_model(name, pretrained=pretrained, features_only=True,
                                       out_indices=(0, 1, 2, 3))
        reductions = self.model.feature_info.reduction()
        if list(reductions) != [4, 8, 16, 32]:
            raise ValueError(f"{name}: expected stages at strides 4/8/16/32, got {reductions}")
        self.out_channels = list(self.model.feature_info.channels())

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        return self.model(x)

    def reparameterize(self):
        """Fuse training-time branches (RepViT / FastViT) into single convs; no-op for others."""
        from timm.utils import reparameterize_model
        self.model = reparameterize_model(self.model)
        return self


def build_trunk(name: str, pretrained: bool = True) -> nn.Module:
    if name not in TRUNKS:
        raise KeyError(f"unknown trunk {name!r}; choose from {sorted(TRUNKS)}")
    spec = TRUNKS[name]
    if "timm" in spec:
        return TimmTrunk(spec["timm"], pretrained=pretrained)
    module, fn = spec["factory"].split(":")                      # custom trunk: "package.module:function"
    return getattr(importlib.import_module(module), fn)(pretrained=pretrained)
