import torch
import torch.nn as nn
import torch.nn.functional as F


class TeacherFeatureAdapter(nn.Module):
    """
    Projects TinyViT multi-scale features into DA3's DINO feature space.

    Input:
        features: list of four [B, V, C, H, W] tensors
        target_size: (teacher_H, teacher_W)

    Output:
        list of four [B, V, teacher_H, teacher_W, teacher_dim] tensors
    """

    def __init__(
        self,
        student_channels=(192, 384, 576, 576),
        teacher_dim=1536,
    ):
        super().__init__()

        self.projections = nn.ModuleList([
            nn.Conv2d(in_channels, teacher_dim, kernel_size=1)
            for in_channels in student_channels
        ])

    def forward(self, features, target_size):
        if len(features) != len(self.projections):
            raise ValueError(
                f"Expected {len(self.projections)} feature maps, "
                f"got {len(features)}"
            )

        adapted = []

        for feature, projection in zip(features, self.projections):
            B, V, C, H, W = feature.shape

            # Merge batch and view dimensions for convolution/interpolation.
            x = feature.reshape(B * V, C, H, W)
            x = projection(x)

            x = F.interpolate(
                x,
                size=target_size,
                mode="bilinear",
                align_corners=False,
            )

            # Restore [B, V, H, W, C] layout.
            x = x.reshape(B, V, x.shape[1], *target_size)
            x = x.permute(0, 1, 3, 4, 2).contiguous()

            adapted.append(x)

        return adapted


def feature_distillation_loss(student_features, teacher_features):
    """
    Cosine feature-matching loss.

    Both inputs should be lists of corresponding
    [B, V, H, W, C] tensors.
    """
    if len(student_features) != len(teacher_features):
        raise ValueError("Student and teacher feature counts differ")

    losses = []

    for student, teacher in zip(student_features, teacher_features):
        student = F.normalize(student, dim=-1)
        teacher = F.normalize(teacher.detach(), dim=-1)

        losses.append(1.0 - (student * teacher).sum(dim=-1).mean())

    return torch.stack(losses).mean()

