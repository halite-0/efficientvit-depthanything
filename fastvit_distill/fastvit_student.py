"""
FastViT student that replaces DA3's encoder.

    image -> FastViT (4 stages) -> shared neck on DA3's patch grid
          -> 4 small adapters -> normalized DA3 features
          -> denormalize() -> DA3's frozen depth head

DA3's target layers are all from the second half of its encoder, so FastViT's
early stages don't match them one to one. Instead, each adapter uses
information from all four stages.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_STUDENT = "fastvit_sa12.apple_dist_in1k"
PATCH_SIZE = 14


def resize_map(x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """
    Resize a feature map [B, C, H, W] to size without skipping any pixels.

    To shrink a map, this resizes it to a whole multiple of the target size,
    then averages. This keeps the grids aligned and avoids adaptive pooling,
    which may not work for these sizes on Apple GPUs.
    """
    factor = max(1, math.ceil(x.shape[-2] / size[0]), math.ceil(x.shape[-1] / size[1]))
    larger = (size[0] * factor, size[1] * factor)
    if tuple(x.shape[-2:]) != larger:
        x = F.interpolate(x, size=larger, mode="bilinear", align_corners=False)
    return F.avg_pool2d(x, factor) if factor > 1 else x


class ConvBlock(nn.Module):
    """
    Residual block: a 7x7 depthwise convolution, then two 1x1 convolutions.
    """

    def __init__(self, dim: int, expansion: int = 2):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim),
            # unlike BatchNorm, this doesn't depend on the batch size.
            nn.GroupNorm(1, dim),
            nn.Conv2d(dim, dim * expansion, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(dim * expansion, dim, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.layers(x)


class FastViTStudent(nn.Module):
    """
    Predict DA3's four encoder feature maps from normalized images.

    Args:
        model_name: timm model name, such as fastvit_sa24.apple_dist_in1k.
        pretrained: Load ImageNet weights. Use False when loading a checkpoint.
        out_dim: Channels in each DA3 feature map (3072 for Giant).
        num_outputs: Number of DA3 feature maps.
        lateral_dim: Channels kept from each FastViT stage.
        neck_dim: Channels in the shared neck.
        num_blocks: Number of ConvBlocks in the shared neck.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_STUDENT,
        pretrained: bool = True,
        out_dim: int = 3072,
        num_outputs: int = 4,
        lateral_dim: int = 128,
        neck_dim: int = 384,
        num_blocks: int = 2,
    ):
        super().__init__()
        # imported here so this file can be imported without timm installed.
        import timm

        self.backbone = timm.create_model(model_name, pretrained=pretrained,
                                          features_only=True)
        channels = self.backbone.feature_info.channels()
        self.laterals = nn.ModuleList(nn.Conv2d(c, lateral_dim, kernel_size=1)
                                      for c in channels)
        self.neck = nn.Sequential(
            nn.Conv2d(lateral_dim * len(channels), neck_dim, kernel_size=1),
            *[ConvBlock(neck_dim) for _ in range(num_blocks)],
        )
        self.adapters = nn.ModuleList(
            nn.Sequential(nn.Conv2d(neck_dim, neck_dim, kernel_size=1), nn.GELU(),
                          nn.Conv2d(neck_dim, out_dim, kernel_size=1))
            for _ in range(num_outputs)
        )
        for adapter in self.adapters:
            # start close to zero, which is the average normalized feature.
            nn.init.trunc_normal_(adapter[-1].weight, std=0.02)
            nn.init.zeros_(adapter[-1].bias)

        # per-channel teacher statistics for each layer. They're saved in
        # checkpoints and have no effect until set_feature_stats() is called.
        self.register_buffer("feature_mean", torch.zeros(num_outputs, out_dim))
        self.register_buffer("feature_std", torch.ones(num_outputs, out_dim))

    @torch.no_grad()
    def set_feature_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        """
        Set the teacher feature mean and std, both [layers, channels].
        """
        for name, value in (("mean", mean), ("std", std)):
            if value.shape != self.feature_mean.shape:
                raise ValueError(f"{name} must have shape {tuple(self.feature_mean.shape)}, "
                                 f"got {tuple(value.shape)}")
            if not torch.isfinite(value).all():
                raise ValueError(f"{name} has NaN or infinite values")
        self.feature_mean.copy_(mean)
        # keep nearly constant channels from causing huge normalized values.
        self.feature_std.copy_(std.clamp(min=1e-4))

    def normalize(self, features: list[torch.Tensor]) -> list[torch.Tensor]:
        """
        Convert teacher features to the normalized scale the student predicts.
        """
        return [(f.float() - mean) / std for f, mean, std
                in zip(features, self.feature_mean, self.feature_std)]

    def denormalize(self, features: list[torch.Tensor]) -> list[torch.Tensor]:
        """
        Convert student predictions back to DA3's scale for the depth head.

        This matters because the head applies LayerNorm across all channels,
        so it depends on how large they are relative to each other.
        """
        return [f.float() * std + mean for f, mean, std
                in zip(features, self.feature_mean, self.feature_std)]

    def forward(self, images: torch.Tensor) -> list[torch.Tensor]:
        """
        Return normalized features, one [B, patches, out_dim] tensor per layer.
        """
        height, width = images.shape[-2:]
        if height % PATCH_SIZE or width % PATCH_SIZE:
            raise ValueError(f"Image size must be a multiple of {PATCH_SIZE}, "
                             f"got {(height, width)}")
        grid = (height // PATCH_SIZE, width // PATCH_SIZE)
        stages = self.backbone(images)
        x = torch.cat([lateral(resize_map(stage, grid))
                       for lateral, stage in zip(self.laterals, stages)], dim=1)
        x = self.neck(x)
        # [B, C, rows, cols] -> [B, rows * cols, C], the same order as DA3.
        return [adapter(x).flatten(2).transpose(1, 2) for adapter in self.adapters]


def fuse_for_inference(student: FastViTStudent) -> FastViTStudent:
    """
    Return a copy with FastViT's training-only branches merged for faster inference.

    The outputs should stay almost the same. Don't train the returned copy.
    """
    from timm.utils import reparameterize_model

    return reparameterize_model(student.eval()).eval()
