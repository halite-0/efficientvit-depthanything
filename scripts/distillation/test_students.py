#!/usr/bin/env python3
"""CPU check that all 4 student trunks plug into the same adapter / DA3 contract.

Random-init weights (no downloads). For every trunk in student_models.trunks.TRUNKS:
  1. output == DA3-GIANT backbone contract at 700x700: 4 x (tokens [B,S,2500,3072], cam [B,S,3072])
  2. student.train() keeps trunk BatchNorm in eval mode
  3. param_groups() covers every parameter exactly once (adapter, trunk)
  4. rebuilding from student.config + state_dict gives identical outputs (checkpoint round trip)
  5. reparameterize() leaves outputs unchanged (RepViT / FastViT)
Plus, once: cross-view attention mixes views of the same scene only, and (if present) the original
TinyViT checkpoint still loads.

    python scripts/distillation/test_students.py [--trunks fastvit_sa24 ...] [--old-ckpt PATH]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

import kd_utils  # noqa: F401  (sys.path setup)
from student_models.da3_student import build_student, load_student_checkpoint
from student_models.trunks import TRUNKS

E = 1536  # DA3-GIANT embed dim


def run(student, x):
    with torch.no_grad():
        feats, _ = student.eval()(x)
    return feats


def check_trunk(name: str, x: torch.Tensor):
    torch.manual_seed(0)
    st = build_student(trunk=name, teacher_dim=E, pretrained_encoder=False)
    b, s, _, h, w = x.shape
    P = (h // 14) * (w // 14)
    feats = run(st, x)
    assert len(feats) == 4
    for tok, cam in feats:
        assert tok.shape == (b, s, P, 2 * E), tok.shape
        assert cam.shape == (b, s, 2 * E) and not cam.any(), "camera tokens should be zeros (cam_out=False)"
        assert torch.isfinite(tok).all()

    st.train()
    bns = [m for m in st.encoder.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    assert all(not m.training for m in bns), "trunk BatchNorm must stay in eval mode"
    assert st.local_blocks[0].training

    groups = st.param_groups(lr=3e-4, trunk_mult=0.2)
    ids = [id(p) for g in groups for p in g["params"]]
    assert len(ids) == len(set(ids)) == sum(1 for _ in st.parameters())
    assert groups[1]["lr"] == 3e-4 * 0.2

    cfg = dict(st.config)
    rebuilt = build_student(teacher_dim=cfg.pop("teacher_dim"), pretrained_encoder=False, **cfg)
    rebuilt.load_state_dict(st.state_dict(), strict=True)
    assert torch.equal(run(rebuilt, x)[0][0], feats[0][0]), "config round trip changed outputs"

    fused = ""
    if hasattr(st.encoder, "reparameterize"):
        st.reparameterize()
        diff = max(float((a[0] - c[0]).abs().max()) for a, c in zip(run(st, x), feats))
        assert diff < 1e-3 * max(1.0, float(feats[0][0].abs().max())), f"reparameterize changed outputs ({diff})"
        fused = f" | fused max diff {diff:.1e}"
    n = st.param_counts()
    print(f"[ok] {name:16s} trunk_res {st.encoder_res} | stages {st.config['stage_channels']} | "
          f"params trunk {n['trunk']/1e6:.1f}M + adapter {n['adapter']/1e6:.1f}M = {n['total']/1e6:.1f}M{fused}")
    return st


def check_cross_view(st, x):
    """Perturbing scene 0 / view 1 must change scene 0 / view 0 (cross-view) but not scene 1."""
    base = torch.stack([t for t, _ in run(st, x)])  # [L, B, S, P, 2E]
    y = x.clone()
    y[0, 1] += 1.0
    d = (torch.stack([t for t, _ in run(st, y)]) - base).abs()
    local0 = float(d[0, 0, 0, :, :E].max())   # level-0 local half: before any cross-view block
    global0 = float(d[:, 0, 0, :, E:].max())  # global halves: after cross-view blocks
    other = float(d[:, 1].max())
    assert local0 == 0.0 and global0 > 0.0 and other == 0.0, (local0, global0, other)
    print(f"[ok] cross-view: other view changes view 0's global tokens (max {global0:.2e}), "
          "not its first local tokens, and never another scene")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trunks", nargs="+", default=list(TRUNKS))
    ap.add_argument("--res", type=int, default=700)
    ap.add_argument("--old-ckpt", default="results/distill/tinyvit_da3giant/best.pt")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    x = torch.randn(2, 2, 3, a.res, a.res)  # 2 scenes x 2 views

    built = [check_trunk(name, x) for name in a.trunks]
    unfused = next((s for s in built if not hasattr(s.encoder, "reparameterize")), None)
    if unfused is not None:
        check_cross_view(unfused, x)
    if a.old_ckpt and Path(a.old_ckpt).exists():
        old, _ = load_student_checkpoint(a.old_ckpt)
        assert old.cam_out and old.cross_view and old.encoder_res == 512 and old.encoder.taps == "post"
        print(f"[ok] original checkpoint {a.old_ckpt} still loads (strict), unchanged settings")
    print("ALL STUDENT CHECKS PASSED")


if __name__ == "__main__":
    main()
