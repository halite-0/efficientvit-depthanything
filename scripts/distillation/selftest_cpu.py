#!/usr/bin/env python3
"""Fast CPU interface test - no downloads, no GPU.

Builds a RANDOM-INIT da3-small (same architecture family as DA3-GIANT, E=384) and a
student with teacher_dim=384, then checks:
  1. student output contract == DA3 backbone output contract (shapes, count)
  2. DA3's own DepthAnything3Net runs end-to-end with the student as backbone
  3. all distillation losses are finite and gradients reach the student
  4. (optional, --manifest) the ASE ZIP dataset yields correctly-shaped batches

    python scripts/distillation/selftest_cpu.py [--manifest data/distillation/ase_manifests/val.jsonl]
"""
from __future__ import annotations

import argparse
import types

import torch

import kd_utils as K


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="")
    ap.add_argument("--res", type=int, default=140)
    ap.add_argument("--views", type=int, default=3)
    a = ap.parse_args()
    torch.manual_seed(0)

    from depth_anything_3.api import DepthAnything3
    from depth_anything_3.model.da3 import DepthAnything3Net
    from student_models.da3_student import build_student
    from distill import compute_losses

    net = DepthAnything3(model_name="da3-small").model.eval()
    for p_ in net.parameters():
        p_.requires_grad_(False)
    tap = K.BackboneTap(net)
    E = K.teacher_dim(net)
    x = torch.randn(1, a.views, 3, a.res, a.res)

    t_feats, t_out = K.run_teacher(net, tap, x)
    student = build_student(teacher_dim=E, pretrained_encoder=False).train()
    s_feats, aux = student(x)

    assert len(s_feats) == len(t_feats) == 4, (len(s_feats), len(t_feats))
    for i, ((st, sc), (tt, tc)) in enumerate(zip(s_feats, t_feats)):
        print(f"level {i}: student tokens {tuple(st.shape)} cam {tuple(sc.shape)} | "
              f"teacher tokens {tuple(tt.shape)} cam {tuple(tc.shape)}")
        assert st.shape == tt.shape and sc.shape == tc.shape, "shape mismatch with DA3 backbone"
    print("[ok] output contract matches DA3 backbone")

    snet = DepthAnything3Net(net=student, head=net.head, cam_dec=net.cam_dec, cam_enc=net.cam_enc).eval()
    with torch.no_grad():
        o = snet(x, None, None, [], False, False, K.REF_VIEW_STRATEGY)
    print("[ok] DepthAnything3Net with student backbone:",
          {k: tuple(v.shape) for k, v in o.items() if torch.is_tensor(v)})
    assert o.depth.shape == t_out.depth.shape

    args = types.SimpleNamespace(head_fp32=True, l_feat=1.0, l_cam=0.5, l_pose=1.0,
                                 l_depth=1.0, l_grad=0.5, l_conf=0.05)
    student.train()
    total, L, _, _ = compute_losses(args, net, student, x, t_feats, t_out)
    print("losses:", {k: round(float(v), 4) for k, v in L.items()}, "total", float(total))
    assert torch.isfinite(total)
    total.backward()
    n_grad = sum(p_.grad is not None and p_.grad.abs().sum() > 0 for p_ in student.parameters())
    n_all = sum(1 for _ in student.parameters())
    print(f"[ok] backward: {n_grad}/{n_all} student tensors received gradient")
    assert n_grad > 0.9 * n_all  # only TinyViT's unused ImageNet classifier should be missing
    assert all(p_.grad is None for p_ in net.parameters()), "teacher/head must stay frozen"
    print(f"student backbone params: {K.count_params(student)/1e6:.1f}M")

    # depth-only head: same depth/conf as the full head, no ray outputs
    with torch.no_grad():
        full = snet(x, None, None, [], False, False, K.REF_VIEW_STRATEGY)
        K.make_head_depth_only(net.head)  # head is shared with snet
        lite = snet(x, None, None, [], False, False, K.REF_VIEW_STRATEGY)
    assert torch.allclose(full.depth, lite.depth, atol=1e-5), \
        f"depth-only head changed depth (max diff {float((full.depth - lite.depth).abs().max())})"
    assert "ray" not in lite and "ray_conf" not in lite
    print("[ok] depth-only head: depth identical to the full head, ray branch skipped")

    if a.manifest:
        from ase_zip_dataset import ASEMultiViewDataset, collate_scenes
        ds = ASEMultiViewDataset(a.manifest, num_views=4, process_res=504, mode="train",
                                 load_depth=True)
        b = collate_scenes([ds[0], ds[1]])
        print("[ok] dataset batch:", tuple(b["images"].shape), tuple(b["gt_depth"].shape),
              "img range", float(b["images"].min()), float(b["images"].max()),
              "gt depth range (m)", float(b["gt_depth"].min()), float(b["gt_depth"].max()))
        print("     members:", b["members"][0])
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
