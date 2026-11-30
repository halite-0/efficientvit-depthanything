import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from student_models.tinyvit_encoder import TinyViTEncoder

import torch

#from student_models.tinyvit_encoder import TinyViTEncoder
from student_models.feature_adapter import TeacherFeatureAdapter


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Device:", device)

    # encoder = TinyViTEncoder(pretrained=True).to(device)
    # adapter = TeacherFeatureAdapter().to(device)
    encoder = TinyViTEncoder(pretrained=False).to(device)
    adapter = TeacherFeatureAdapter().to(device)

    encoder.eval()

# One image, one view for the initial shape test.
    images = torch.randn(1, 1, 3, 512, 512, device=device)

    with torch.no_grad():
        features = encoder(images)

    print("\nTinyViT features:")
    for i, feat in enumerate(features):
        print(f"Stage {i}: {tuple(feat.shape)}")

    target_size = (36, 36)

    adapted = adapter(features, target_size)

    print("\nAdapted features:")
    for i, feat in enumerate(adapted):
        print(f"Stage {i}: {tuple(feat.shape)}")


if __name__ == "__main__":
    main()

