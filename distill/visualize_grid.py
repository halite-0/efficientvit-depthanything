"""Test-image grid: rows = test frames, columns = RGB | ground truth | DA3 teacher | student | cross-view student.

  python -m distill.visualize_grid --run runs/stage1_s320 --xview-run runs/stage1_s320_xview     (GPU: use run_visualize_grid.sh)

One frame per test scene by default (40 rows), written as pages of --rows-per-page rows to <run>/viz/test_grid_pN.png.
--per-scene K takes K evenly spread frames per scene instead.
Depth panels: median-scaled to the ground truth, one shared color range per row (GT 2-98 percentile, near = warm),
and annotated with AbsRel vs ground truth (lower is better; the teacher's own number is the ceiling).
Teacher and student see the single frame. The cross-view student gets 4 views (this frame + the 3 following frames of the
scene, 10 raw frames apart, as in training) and the panel shows this frame's depth. Skip it with no --xview-run.
Ground-truth units/convention are unverified (see eval_stage1.py), so compare the models to each other.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from distill.data import IMAGENET_MEAN, IMAGENET_STD, list_frames  # noqa: E402
from distill.eval_stage1 import EvalSet, aligned_metrics, load_models, predict  # noqa: E402
from distill.models import RepViTStudent, _Fp32Out, backbone_spec  # noqa: E402

VIEWS_XVIEW = 4


def load_student(net, ckpt: Path, device):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    ta = ck["args"]
    spec = backbone_spec(net)
    st = RepViTStudent(spec["out_dim"], spec["n_layers"], ta["student"], pretrained=False, dim=ta["dim"],
                       xview=ta.get("xview", False)).to(device)
    st.load_state_dict(ck["student"]); st.eval()
    print(f"[ckpt] {ckpt}: step {ck['step']}, xview={ta.get('xview', False)}")
    return st, ck["step"]


def pick_rows(root: Path, scenes: list[str], per_scene: int):
    """-> list of (scene, files[VIEWS_XVIEW], anchor_pos): anchor frame plus following frames of the same scene."""
    rows = []
    for s in scenes:
        fs = list_frames(root, 10, None, scenes=[s])
        lo, hi = 1, len(fs) - 3                                   # anchor index range so that fs[i-1 : i+3] exists
        for i in np.unique(np.linspace(lo, hi, per_scene + 2)[1:-1].round().astype(int)) if per_scene > 1 else [(lo + hi) // 2]:
            rows.append((s, fs[i - 1:i - 1 + VIEWS_XVIEW], 1))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True, help="baseline run dir (last.pt)")
    ap.add_argument("--xview-run", type=Path, default=None, help="cross-view run dir (last.pt); omit to drop the column")
    ap.add_argument("--split-file", type=Path, default=Path("distill/splits/ase_400_320-40-40_seed0.json"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--per-scene", type=int, default=1)
    ap.add_argument("--rows-per-page", type=int, default=8)
    ap.add_argument("--size", default="max")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--random-teacher", action="store_true", help="tests only")
    ap.add_argument("--out-dir", type=Path, default=None)
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else torch.device(a.device)
    amp = dict(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")
    split = json.load(open(a.split_file))
    root = Path(split["root_hint"])
    rows = pick_rows(root, split[a.split], a.per_scene)

    net, student, ck = load_models(argparse.Namespace(ckpt=a.run / "last.pt", random_teacher=a.random_teacher), device)
    sbb = _Fp32Out(student)
    xv = None
    if a.xview_run:
        xst, _ = load_student(net, a.xview_run / "last.pt", device)
        xv = _Fp32Out(xst)
    ds = EvalSet([r[1] for r in rows], a.size)
    cols = ["RGB", "ground truth", "DA3 teacher", f"student\n(step {ck['step']})"] + (["cross-view student\n(4 views)"] if xv else [])
    out_dir = a.out_dir or a.run / "viz"
    out_dir.mkdir(parents=True, exist_ok=True)

    pages = [list(range(i, min(i + a.rows_per_page, len(rows)))) for i in range(0, len(rows), a.rows_per_page)]
    for pi, idxs in enumerate(pages, 1):
        fig, axes = plt.subplots(len(idxs), len(cols), figsize=(3.6 * len(cols), H := 3.9 * len(idxs) + 1.4), squeeze=False)
        for r, i in enumerate(idxs):
            scene, files, ap_ = rows[i]
            x, gt, _ = ds[i]                                       # x: (4,3,H,W) views of this scene, gt: (4,H,W)
            g = gt[ap_]
            valid = g > 0
            xa = x[ap_][None, None].to(device)                     # the single anchor frame
            t = predict(net, net.backbone, xa, amp)[0, 0].cpu()
            s = predict(net, sbb, xa, amp)[0, 0].cpu()
            preds = [t, s]
            if xv:
                preds.append(predict(net, xv, x[None].to(device), amp)[0, ap_].cpu())
            scaled = [p * (g[valid].median() / p[valid].median().clamp(min=1e-6)) for p in preds]
            lo, hi = np.percentile(g[valid].numpy(), [2, 98])
            rgb = (x[ap_] * IMAGENET_STD + IMAGENET_MEAN).clamp(0, 1).permute(1, 2, 0).numpy()
            panels = [(rgb, None, "")]
            panels.append((np.where(valid, g.numpy(), np.nan), (lo, hi), ""))
            for p in scaled:
                m = aligned_metrics(p, g, valid)
                panels.append((p.numpy(), (lo, hi), f"AbsRel {m['absrel']:.3f}  d1 {m['delta1']:.2f}" if m else ""))
            for c, (img, rng, note) in enumerate(panels):
                ax = axes[r, c]
                ax.imshow(img) if rng is None else ax.imshow(img, cmap="turbo_r", vmin=rng[0], vmax=rng[1])
                ax.set_xticks([]); ax.set_yticks([])
                if note:
                    ax.text(0.02, 0.97, note, transform=ax.transAxes, va="top", fontsize=11, color="white",
                            bbox=dict(facecolor="black", alpha=0.6, pad=2, lw=0))
                if r == 0:
                    ax.set_title(cols[c], fontsize=17, fontweight="bold", pad=10)
            axes[r, 0].set_ylabel(f"scene {scene}\n{Path(files[ap_]).stem}", fontsize=12)
        fig.suptitle(f"{a.split.capitalize()} frames, page {pi}/{len(pages)}\n"
                     "depth median-scaled to ground truth, same color range per row; label = AbsRel / delta1 vs ground truth",
                     fontsize=18, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 1 - 1.0 / H))   # fixed ~1 in strip for the title
        fig.subplots_adjust(hspace=0.12, wspace=0.04)
        out = out_dir / f"{a.split}_grid_p{pi}.png"
        fig.savefig(out, dpi=80); plt.close(fig)
        print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
