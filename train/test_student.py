"""Check a student against the contract in train/students/__init__.py, without a GPU or the real teacher.
  python -m train.test_student --student repvit --student-kwargs '{"pretrained_encoder": false, "trunk_res": 224}' --size 224 [--out-dim 3072]
Prints the parameter count and whether the views exchange information (a monocular student prints 'no')."""
from __future__ import annotations

import argparse
import json

import torch

from train.students import build_student


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--student-kwargs", default="{}")
    ap.add_argument("--out-dim", type=int, default=3072, help="DA3-GIANT: 3072")
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--size", type=int, default=196, help="small is fine, must be a multiple of 14")
    a = ap.parse_args()
    st = build_student(a.student, a.out_dim, a.n_layers, **json.loads(a.student_kwargs)).train()
    n = (a.size // 14) ** 2
    x = torch.randn(1, 4, 3, a.size, a.size)
    out = st(x, cam_token=None, export_feat_layers=[], ref_view_strategy="first")
    assert isinstance(out, tuple) and len(out) == 2, "forward must return (feats, aux)"
    feats, aux = out
    assert len(feats) == a.n_layers, f"expected {a.n_layers} (patch, camera) pairs, got {len(feats)}"
    for i, (p, c) in enumerate(feats):
        assert p.shape == (1, 4, n, a.out_dim), f"layer {i}: patch tokens {tuple(p.shape)}, expected {(1, 4, n, a.out_dim)}"
        assert c.shape == (1, 4, a.out_dim), f"layer {i}: camera token {tuple(c.shape)}, expected {(1, 4, a.out_dim)}"
        assert torch.isfinite(p).all() and torch.isfinite(c).all(), f"layer {i}: non-finite output"
    sum(p.float().square().mean() + c.float().square().mean() for p, c in feats).backward()
    assert all(q.grad is not None for q in st.parameters() if q.requires_grad), "some parameters get no gradient"
    with torch.no_grad():
        st.eval()
        y = x.clone(); y[:, 1:] = torch.randn_like(y[:, 1:])
        mixes = not torch.allclose(st(x)[0][-1][0][:, 0], st(y)[0][-1][0][:, 0], atol=1e-5)
    print(f"student '{a.student}' OK: {sum(q.numel() for q in st.parameters()) / 1e6:.2f}M parameters, "
          f"{a.n_layers} x (patch {tuple(feats[0][0].shape)}, camera {tuple(feats[0][1].shape)}); views exchange information: {'yes' if mixes else 'no'}")


if __name__ == "__main__":
    main()
