"""Student registry. A student is an nn.Module that replaces DA3's backbone. THE CONTRACT (what train.py and DA3's depth head rely on):

    student(x, cam_token=None, export_feat_layers=None, ref_view_strategy=None, **kw) -> (feats, aux)
      x     [B, S, 3, H, W]   ImageNet-normalized, S views of one scene (S=4 in training), H, W multiples of 14 (700 -> 50x50 patches)
      feats tuple of 4 (patch tokens [B, S, (H//14)*(W//14), C], camera token [B, S, C]),  C = out_dim = 3072 for DA3-GIANT
      aux   []                (unused)
    Row-major patch order, no cls/camera token inside the patch tokens. View 0 is the reference view. Outputs may be bf16 under autocast
    (train.py casts to fp32). Views must be able to exchange information (that is the adapter's job); a per-view trunk is fine inside.

To add a student: write train/students/<name>.py with `build(out_dim: int, n_layers: int, **kwargs) -> nn.Module`, add it to LAZY below,
then check it with `python -m train.test_student --student <name>` and run train.py with `--student <name>`.
"""
from __future__ import annotations

import importlib

LAZY = {
    # the shared adapter + one of four timm/TinyViT trunks (student_models/, PR #1); see adapter.py
    "repvit": "train.students.adapter:build_repvit",
    "tinyvit": "train.students.adapter:build_tinyvit",
    "fastvit": "train.students.adapter:build_fastvit",
    "efficientvit": "train.students.adapter:build_efficientvit",
}


def build_student(name: str, out_dim: int, n_layers: int, **kwargs):
    if name not in LAZY:
        raise KeyError(f"unknown student '{name}'; registered: {sorted(LAZY)} (add it to train/students/__init__.py)")
    module, fn = LAZY[name].split(":")
    return getattr(importlib.import_module(module), fn)(out_dim=out_dim, n_layers=n_layers, **kwargs)
