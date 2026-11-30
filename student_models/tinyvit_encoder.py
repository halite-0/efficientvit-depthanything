
import sys
from pathlib import Path

import torch
import torch.nn as nn


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TINYVIT_MODELS = PROJECT_ROOT / "student_models" / "TinyViT" / "models"

if str(TINYVIT_MODELS) not in sys.path:
    sys.path.insert(0, str(TINYVIT_MODELS))

from tiny_vit import tiny_vit_21m_512


class TinyViTEncoder(nn.Module):
    """
    TinyViT-21M-512 spatial feature extractor.

    Input:
        [B, 3, 512, 512]
        or
        [B, V, 3, 512, 512]

    Output:
        Four spatial feature maps:
        [B, V, 192, 64, 64]
        [B, V, 384, 32, 32]
        [B, V, 576, 16, 16]
        [B, V, 576, 16, 16]

    Each view is processed independently.
    """

    def __init__(self, pretrained=True):
        super().__init__()

        self.model = tiny_vit_21m_512(pretrained=pretrained)

        self.out_channels = [192, 384, 576, 576]

    def forward(self, images):

        if images.ndim == 4:
            images = images.unsqueeze(1)

        if images.ndim != 5:
            raise ValueError(
                f"Expected [B,V,3,H,W] or [B,3,H,W], "
                f"got {tuple(images.shape)}"
            )

        B, V, C, H, W = images.shape

        if C != 3 or (H, W) != (512, 512):
            raise ValueError(
                f"Expected [B,V,3,512,512], got {tuple(images.shape)}"
            )

        # Flatten views into the batch dimension.
        x = images.reshape(B * V, C, H, W)

        # [B*V, 96, 128, 128]
        x = self.model.patch_embed(x)

        features = []

        for i, layer in enumerate(self.model.layers):

            # IMPORTANT:
            # Keep x in TinyViT's expected format between stages.
            # Stage 0 takes BCHW; later stages take BLC.
            x = layer(x)

            # Determine the output spatial resolution.
            stage_h, stage_w = layer.input_resolution

            if layer.downsample is not None:
                stage_h //= 2
                stage_w //= 2

            # All stage outputs should now be flattened tokens.
            if x.ndim != 3:
                raise RuntimeError(
                    f"Stage {i} returned {x.ndim}D tensor "
                    f"with shape {tuple(x.shape)}; expected [B,L,C]"
                )

            if x.shape[1] != stage_h * stage_w:
                raise RuntimeError(
                    f"Stage {i}: token count {x.shape[1]} "
                    f"does not match spatial size "
                    f"{stage_h}x{stage_w}"
                )

            # Create a spatial copy for downstream feature matching.
            # Do not overwrite x: the next TinyViT stage needs tokens.
            spatial = x.transpose(1, 2).reshape(
                B * V,
                x.shape[-1],
                stage_h,
                stage_w,
            )

            spatial = spatial.reshape(
                B,
                V,
                x.shape[-1],
                stage_h,
                stage_w,
            )

            features.append(spatial)

        return features

def build_tinyvit_encoder(pretrained=True):
    return TinyViTEncoder(pretrained=pretrained)