
import torch
from depth_anything_3.api import DepthAnything3

DEVICE = "cpu"

MODEL_ID = "depth-anything/DA3-GIANT"

# Load the cached Hugging Face model.
model = DepthAnything3.from_pretrained(MODEL_ID)
model = model.to(DEVICE).eval()

# print("Model loaded")
# print("Device:", DEVICE)

# # Inspect the actual encoder and decoder configuration.
net = model.model

# print("\nBackbone:")
# print("Embedding dimension:", net.backbone.pretrained.embed_dim)
# print("Patch size:", net.backbone.pretrained.patch_size)
# print("Number of blocks:", len(net.backbone.pretrained.blocks))
# print("Output layers:", net.backbone.out_layers)

# print("\nDecoder:")
# print("Head:", type(net.head).__name__)
# print("Head input dimension:", net.head.norm.normalized_shape)
# print("Projection input dimensions:")
# for proj in net.head.projects:
#     print(proj.in_channels, "->", proj.out_channels)

# # Print actual attention configuration.
# vit = net.backbone.pretrained
# print("\nAttention configuration:")
# print("alt_start:", vit.alt_start)
# print("cat_token:", vit.cat_token)
# print("register tokens:", vit.num_register_tokens)

# print("\nInspection complete.")
import torch

net.eval()

x = torch.randn(1, 2, 3, 518, 518)

with torch.inference_mode():
    output = net(
        x,
        export_feat_layers=[11, 13, 14, 15, 19, 27, 33, 39],
    )

print("Predicted depth:", output.depth.shape)

for name, feature in output.aux.items():
    print(name, feature.shape)