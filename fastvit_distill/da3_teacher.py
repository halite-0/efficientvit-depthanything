"""
Frozen single-view DA3 teacher, split into an encoder and a depth head.

This doesn't use DepthAnything3.forward() for two reasons:
  - It runs in inference mode, and PyTorch can't use those outputs to train
    the student.
  - DA3 chunks its depth head by number of views. With one view per image, the
    whole batch would go through the head at once at full resolution.

The camera and Gaussian splatting modules aren't kept, because the depth head
only uses the encoder's patch features.
"""

from __future__ import annotations

import torch
import torch.nn as nn

DEFAULT_MODEL = "depth-anything/DA3-GIANT"
PATCH_SIZE = 14


class DA3Teacher(nn.Module):
    def __init__(self, model_id: str = DEFAULT_MODEL):
        super().__init__()
        # imported here so this file can be imported without DA3 installed.
        from depth_anything_3.api import DepthAnything3

        # strict=True stops missing weights from being left randomly initialized.
        net = DepthAnything3.from_pretrained(model_id, strict=True).model
        if not hasattr(net, "backbone") or not hasattr(net, "head"):
            raise ValueError(f"{model_id} doesn't have a single encoder and depth head "
                             "(nested DA3 models aren't supported)")
        self.backbone = net.backbone
        self.head = net.head
        self.out_layers = list(net.backbone.out_layers)
        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True) -> "DA3Teacher":
        # keep the teacher in eval mode, even if a parent module calls train().
        return super().train(False)

    @torch.no_grad()
    def encode(self, images: torch.Tensor) -> list[torch.Tensor]:
        """
        Encode normalized images [B, 3, H, W], each as its own single-view scene.

        Returns one float32 tensor per output layer, each [B, patches, channels].
        The first half of the channels comes from the latest within-image block,
        and the second half comes from the output layer itself. Only the second
        half goes through the encoder's final norm, so their scales can differ.
        """
        height, width = images.shape[-2:]
        if height % PATCH_SIZE or width % PATCH_SIZE:
            raise ValueError(f"Image size must be a multiple of {PATCH_SIZE}, "
                             f"got {(height, width)}")
        device_type = images.device.type
        use_bf16 = device_type != "cuda" or torch.cuda.is_bf16_supported()
        dtype = torch.bfloat16 if use_bf16 else torch.float16
        with torch.autocast(device_type=device_type, dtype=dtype):
            # [B, 1, 3, H, W] makes every image a separate one-view scene.
            outputs, _ = self.backbone(images.unsqueeze(1), cam_token=None,
                                       export_feat_layers=[])
        # each output is (patch features [B, 1, N, C], camera token).
        return [patches.squeeze(1).float() for patches, _ in outputs]

    def decode(
        self,
        features: list[torch.Tensor],
        height: int,
        width: int,
        chunk_size: int = 4,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Run the frozen depth head on features shaped like encode()'s outputs.

        Returns depth and confidence, both [B, H, W]. This allows gradients, so
        a depth loss can train the student through the frozen head. Use
        torch.no_grad() when decoding teacher features. Chunking lowers peak
        memory without gradients. With gradients, each chunk's activations
        stay in memory until backward().
        """
        depths, confidences = [], []
        with torch.autocast(device_type=features[0].device.type, enabled=False):
            for start in range(0, features[0].shape[0], chunk_size):
                # the head expects (features, ...) tuples with a view dimension.
                chunk = [(f[start:start + chunk_size].float().unsqueeze(1),)
                         for f in features]
                output = self.head(chunk, height, width, patch_start_idx=0)
                depths.append(output["depth"].squeeze(1))
                confidences.append(output["depth_conf"].squeeze(1))
        return torch.cat(depths), torch.cat(confidences)
