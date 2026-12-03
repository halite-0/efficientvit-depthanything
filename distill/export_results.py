"""Export a student's depth images in the shared results layout (see results/tools/build_results.py on main):
  <out-dir>/vis/<tag>_scene400_frame00.png     700x700 colorized depth (shared blue colormap, GT 2nd-98th percentile range), median-scaled to GT
  <out-dir>/depth/<tag>_scene400_frame00.png   uint16 millimetres, median-scaled to GT, 0 = invalid
Scenes 400-409 (split file), first 20 consecutive frames each, frame index 0-19, 700x700 center crop, 1 view. GPU: run_export_results.sh
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from distill.data import list_frames  # noqa: E402
from distill.eval_stage1 import EvalSet, load_models, predict  # noqa: E402
from distill.models import _Fp32Out  # noqa: E402
from distill.render_depth import DEPTH_CMAP, colorize  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--tag", default="repvit")
    ap.add_argument("--split-file", type=Path, default=Path("distill/splits/ase_400-409_extra.json"))
    ap.add_argument("--first-per-scene", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=5)
    ap.add_argument("--scenes", nargs="+", default=None, help="subset (smoke tests)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--random-teacher", action="store_true", help="tests only")
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dict(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")
    split = json.load(open(a.split_file))
    root = Path(split["root_hint"])
    net, student, _ = load_models(argparse.Namespace(ckpt=a.ckpt, random_teacher=a.random_teacher), device)
    sbb = _Fp32Out(student)
    for k in ("vis", "depth"):
        (a.out_dir / k).mkdir(parents=True, exist_ok=True)
    for scene in a.scenes or split["test"]:
        files = list_frames(root, 1, None, scenes=[scene])[: a.first_per_scene]
        ds = EvalSet([[f] for f in files], "max")
        for b0 in range(0, len(files), a.batch_size):
            idx = list(range(b0, min(b0 + a.batch_size, len(files))))
            items = [ds[i] for i in idx]
            S_ = predict(net, sbb, torch.stack([it[0] for it in items]).to(device), amp)[:, 0].cpu()
            for j, i in enumerate(idx):
                g = items[j][1][0].numpy()                       # GT, mm
                valid = g > 0
                d = S_[j].numpy()
                d = d * (np.median(g[valid]) / max(float(np.median(d[valid])), 1e-6))
                lo, hi = np.percentile(g[valid], [2, 98])
                name = f"{a.tag}_scene{scene}_frame{i:02d}.png"
                colorize(d, lo, hi, DEPTH_CMAP).save(a.out_dir / "vis" / name)
                Image.fromarray(np.where(valid, np.clip(d, 0, 65534), 0).round().astype(np.uint16)).save(a.out_dir / "depth" / name)
        print(f"scene {scene}: {len(files)} frames", flush=True)


if __name__ == "__main__":
    main()
