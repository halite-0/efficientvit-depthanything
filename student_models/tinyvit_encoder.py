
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

    def __init__(self, pretrained=True, taps="post"):
        super().__init__()

        self.model = tiny_vit_21m_512(pretrained=pretrained)

        # "post": output of each stage after its downsample -> strides 8/16/32/32 (original).
        # "pre":  output of each stage before its downsample -> strides 4/8/16/32, the same
        #         pyramid timm features_only gives for RepViT / FastViT / EfficientViT:
        #         [B, V, 96, 128, 128], [B, V, 192, 64, 64], [B, V, 384, 32, 32], [B, V, 576, 16, 16]
        assert taps in ("post", "pre"), taps
        self.taps = taps
        if taps == "pre":
            # Feature extractor only, like timm features_only: drop the unused ImageNet classifier
            # (~0.6M params) so parameter counts compare like for like. "post" keeps it so the
            # original checkpoint still loads strictly.
            self.model.norm_head = nn.Identity()
            self.model.head = nn.Identity()
        self.out_channels = [192, 384, 576, 576] if taps == "post" else [96, 192, 384, 576]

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

        if self.taps == "pre":
            # Same computation as layer(x); just read x between the blocks and the downsample.
            # Stage 0 (MBConv) works on [N, C, H, W]; later stages on [N, L, C].
            for layer in self.model.layers:
                for blk in layer.blocks:
                    x = blk(x)
                if x.ndim == 3:
                    h, w = layer.input_resolution
                    spatial = x.transpose(1, 2).reshape(B * V, x.shape[-1], h, w)
                else:
                    spatial = x
                features.append(spatial.reshape(B, V, *spatial.shape[1:]))
                if layer.downsample is not None:
                    x = layer.downsample(x)
            return features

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


def build_tinyvit_encoder_pre(pretrained=True):
    """Strides 4/8/16/32 (pre-downsample taps); use via --encoder-factory."""
    return TinyViTEncoder(pretrained=pretrained, taps="pre")