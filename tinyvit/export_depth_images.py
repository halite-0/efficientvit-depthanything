#!/usr/bin/env python3
"""Colour the depth maps saved by evaluation/evaluate.py (--save-depth) with the report's blue scale.

For every test frame writes <out>/<name>/<scene>_<frame>.png for the student and <out>/DA3-GIANT/<scene>_<frame>.png.
Each prediction is median-scaled to the ground truth (the scales stored in the .npz) and coloured on that frame's
ground-truth 2nd-98th percentile range, so the same frame is directly comparable across models. Pixels without
ground truth (outside the fisheye image) are gray. Only predictions are written: no ASE images or ground truth.

    python tinyvit/export_depth_images.py --depth-dir consistent_depthmaps/tinyvit_21m --name tinyvit_21m
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from depth_colors import colorize_depth, depth_range


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--depth-dir", required=True, help="folder with <scene>.npz from evaluate.py --save-depth")
    p.add_argument("--name", required=True, help="student folder name (the NAME used for the eval)")
    p.add_argument("--out", default="results/images")
    p.add_argument("--size", type=int, default=700, help="output side in px")
    p.add_argument("--no-teacher", action="store_true", help="skip DA3-GIANT (already exported)")
    a = p.parse_args()

    models = [(a.name, "student")] + ([] if a.no_teacher else [("DA3-GIANT", "teacher")])
    for name, _ in models:
        (Path(a.out) / name).mkdir(parents=True, exist_ok=True)
    n = 0
    for f in sorted(Path(a.depth_dir).glob("*.npz")):
        z = np.load(f)
        for i, frame in enumerate(z["frames"]):
            gt = z["gt"][i].astype(np.float32)
            valid = gt > 0
            lo, hi = depth_range(gt, valid)
            for name, key in models:
                d = z[key][i].astype(np.float32) * float(z[f"{key}_vs_gt_scale"][i])
                img = Image.fromarray(colorize_depth(d, lo, hi, valid))
                if a.size != img.width:
                    img = img.resize((a.size, a.size), Image.BILINEAR)
                img.save(Path(a.out) / name / f"{f.stem}_{int(frame)}.png", optimize=True)
                n += 1
    print(f"wrote {n} images to {a.out}/{{{', '.join(m for m, _ in models)}}}")


if __name__ == "__main__":
    main()
