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
        from depth_anything_3.model.dualdpt import DualDPT

        # strict=True stops missing weights from being left randomly initialized.
        net = DepthAnything3.from_pretrained(model_id, strict=True).model
        if not hasattr(net, "backbone") or not isinstance(getattr(net, "head", None), DualDPT):
            raise ValueError(f"{model_id} doesn't have a single encoder and a DualDPT head "
                             "(nested, mono and metric DA3 models aren't supported)")
        self.backbone = net.backbone
        self.head = net.head
        self.out_layers = list(net.backbone.out_layers)
        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True) -> "DA3Teacher":
        # keep the teacher in eval mode, even if a parent module calls train().
        return super().train(False)

    @torch.no_grad()
    def encode(self, images: torch.Tensor,
               mixed_precision: bool = True) -> list[torch.Tensor]:
        """
        Encode normalized images [B, 3, H, W], each as its own single-view scene.

        mixed_precision=False uses fp32, which is better for CPU timing because
        many CPUs are slow at bf16.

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
        with torch.autocast(device_type=device_type, dtype=dtype, enabled=mixed_precision):
            # [B, 1, 3, H, W] makes every image a separate one-view scene.
            outputs, _ = self.backbone(images.unsqueeze(1), cam_token=None,
                                       export_feat_layers=[])
        # each output is (patch features [B, 1, N, C], camera token).
        return [patches.squeeze(1).float() for patches, _ in outputs]

    def depth_head_params(self) -> int:
        """
        Count the head's parameters, leaving out the ray-only layers.
        """
        return sum(p.numel() for name, p in self.head.named_parameters()
                   if "_aux" not in name)

    def _decode_depth_only(
        self, features: list[torch.Tensor], height: int, width: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Run the depth half of DualDPT._forward_impl() and skip the ray half.

        The halves share their input layers, but their later layers are
        separate, so the depth output is the same. test_student.py checks this.
        """
        from depth_anything_3.model.utils.head_utils import custom_interpolate

        head, scratch = self.head, self.head.scratch
        rows, cols = height // head.patch_size, width // head.patch_size
        maps = []
        for stage, feature in enumerate(features):
            x = head.norm(feature)
            x = x.permute(0, 2, 1).reshape(x.shape[0], x.shape[2], rows, cols)
            x = head.projects[stage](x)
            if head.pos_embed:
                x = head._add_pos_embed(x, width, height)
            maps.append(head.resize_layers[stage](x))

        layer1 = scratch.layer1_rn(maps[0])
        layer2 = scratch.layer2_rn(maps[1])
        layer3 = scratch.layer3_rn(maps[2])
        layer4 = scratch.layer4_rn(maps[3])
        x = scratch.refinenet4(layer4, size=layer3.shape[2:])
        x = scratch.refinenet3(x, layer3, size=layer2.shape[2:])
        x = scratch.refinenet2(x, layer2, size=layer1.shape[2:])
        x = scratch.output_conv1(scratch.refinenet1(x, layer1))

        size = (int(rows * head.patch_size / head.down_ratio),
                int(cols * head.patch_size / head.down_ratio))
        x = custom_interpolate(x, size, mode="bilinear", align_corners=True)
        if head.pos_embed:
            x = head._add_pos_embed(x, width, height)
        x = scratch.output_conv2(x)
        depth = head._apply_activation_single(x[:, :-1], head.activation).squeeze(1)
        confidence = head._apply_activation_single(x[:, -1], head.conf_activation)
        return depth, confidence

    def decode(
        self,
        features: list[torch.Tensor],
        height: int,
        width: int,
        chunk_size: int = 4,
        full_head: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Run the frozen depth head on features shaped like encode()'s outputs.

        By default, this skips the ray prediction, which isn't needed for depth.
        full_head=True runs DA3's original head, as in the step 3 baseline.

        Returns depth and confidence, both [B, H, W]. This allows gradients, so
        a depth loss can train the student through the frozen head. Use
        torch.no_grad() when decoding teacher features. Chunking lowers peak
        memory without gradients. With gradients, each chunk's activations
        stay in memory until backward().
        """
        depths, confidences = [], []
        with torch.autocast(device_type=features[0].device.type, enabled=False):
            for start in range(0, features[0].shape[0], chunk_size):
                chunk = [f[start:start + chunk_size].float() for f in features]
                if full_head:
                    # this expects (features, ...) tuples with a view dimension.
                    output = self.head([(f.unsqueeze(1),) for f in chunk],
                                       height, width, patch_start_idx=0)
                    depth = output["depth"].squeeze(1)
                    confidence = output["depth_conf"].squeeze(1)
                else:
                    depth, confidence = self._decode_depth_only(chunk, height, width)
                depths.append(depth)
                confidences.append(confidence)
        return torch.cat(depths), torch.cat(confidences)
