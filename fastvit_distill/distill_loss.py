"""
Distillation losses: total = alpha * feature loss + beta * depth loss.

    feature loss: MSE between normalized student and teacher features, averaged
                  over DA3's output layers
    depth loss:   L1 between student and teacher log depth, without rescaling

Both ignore areas outside the fisheye image. They don't use ground-truth depth.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from da3_teacher import PATCH_SIZE, DA3Teacher
from fastvit_student import FastViTStudent


@dataclass
class DistillConfig:
    alpha: float = 1.0  # feature loss weight
    beta: float = 1.0  # depth loss weight (0 skips the depth head)
    head_chunk: int = 4  # images sent through the depth head at a time

    def __post_init__(self) -> None:
        if min(self.alpha, self.beta) < 0 or self.alpha + self.beta == 0:
            raise ValueError("alpha and beta can't be negative or both be 0")
        if self.head_chunk < 1:
            raise ValueError("head_chunk must be at least 1")


def patch_weights(image_valid: torch.Tensor) -> torch.Tensor:
    """
    Convert a pixel mask [B, H, W] to patch weights [B, patches].

    Each weight is the fraction of the patch that's inside the image.
    """
    return F.avg_pool2d(image_valid[:, None].float(), PATCH_SIZE).flatten(1)


def compute_losses(
    student: FastViTStudent,
    teacher: DA3Teacher,
    student_features: list[torch.Tensor],
    teacher_features: list[torch.Tensor],
    teacher_depth: torch.Tensor | None,
    image_valid: torch.Tensor,
    config: DistillConfig,
    total_patches: torch.Tensor | None = None,
    total_pixels: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """
    Calculate the losses for a whole batch, or for one chunk of it.

    student_features are normalized, as returned by the student.
    teacher_features use DA3's original scale. For a chunk, pass the whole
    batch's total_patches and total_pixels. The chunk losses then add up to the
    whole-batch loss.

    Returns "total", "feature", "depth" and "layers" (the feature loss for each
    layer). A loss with a weight of 0 is skipped and returned as 0.
    """
    height, width = image_valid.shape[-2:]
    weights = patch_weights(image_valid)
    # avoid dividing by zero if nothing is inside the image.
    total_patches = (weights.sum() if total_patches is None else total_patches).clamp(min=1e-6)
    total_pixels = (image_valid.sum() if total_pixels is None else total_pixels).clamp(min=1)

    layers = torch.zeros(len(student_features), device=weights.device)
    depth_loss = torch.zeros((), device=weights.device)
    # calculate the losses in fp32, even if the student used mixed precision.
    with torch.autocast(device_type=weights.device.type, enabled=False):
        if config.alpha > 0:
            layers = torch.stack([
                ((ours.float() - target).square().mean(dim=-1) * weights).sum() / total_patches
                for ours, target in zip(student_features, student.normalize(teacher_features))
            ])
        if config.beta > 0:
            if teacher_depth is None:
                raise ValueError("teacher_depth is required when beta > 0")
            depth, _ = teacher.decode(student.denormalize(student_features), height, width,
                                      config.head_chunk)
            error = (depth.clamp(min=1e-6).log() - teacher_depth.clamp(min=1e-6).log()).abs()
            depth_loss = error[image_valid].sum() / total_pixels
        feature_loss = layers.mean()
        total = config.alpha * feature_loss + config.beta * depth_loss
    return {"total": total, "feature": feature_loss, "depth": depth_loss, "layers": layers}


def backward_in_chunks(
    student: FastViTStudent,
    teacher: DA3Teacher,
    student_features: list[torch.Tensor],
    teacher_features: list[torch.Tensor],
    teacher_depth: torch.Tensor | None,
    image_valid: torch.Tensor,
    config: DistillConfig,
    loss_scale: float = 1.0,
) -> dict[str, torch.Tensor]:
    """
    Calculate the losses and add their gradients to the student's weights.

    This matches compute_losses(...)["total"].backward(), apart from rounding,
    but only keeps one chunk of the depth head's activations at a time:

      1. For each chunk, run the losses and the depth head, then backpropagate
         only as far as the student's features.
      2. Combine those gradients and backpropagate through the student once.

    student_features must still be connected to the student. Only the gradients
    are multiplied by loss_scale. The returned losses are detached and unscaled.
    """
    total_patches = patch_weights(image_valid).sum()
    total_pixels = image_valid.sum()
    feature_grads = [torch.zeros_like(f) for f in student_features]
    sums: dict[str, torch.Tensor] = {}

    for start in range(0, image_valid.shape[0], config.head_chunk):
        part = slice(start, start + config.head_chunk)
        # detached copies stop this backward pass before it reaches the student.
        inputs = [f[part].detach().float().requires_grad_() for f in student_features]
        losses = compute_losses(
            student, teacher, inputs, [f[part] for f in teacher_features],
            None if teacher_depth is None else teacher_depth[part],
            image_valid[part], config, total_patches, total_pixels)
        (losses["total"] * loss_scale).backward()
        for grad, chunk_input in zip(feature_grads, inputs):
            grad[part] = chunk_input.grad.to(grad.dtype)
        for name, value in losses.items():
            sums[name] = sums.get(name, 0) + value.detach()

    torch.autograd.backward(student_features, feature_grads)
    return sums
