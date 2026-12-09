#!/usr/bin/env python3
"""
Re-render depth-map PNGs from the .npz files that evaluate.py --save-depth wrote, without a GPU.

Uses evaluate.py's own save_previews, so the PNGs are identical to the ones an
accuracy run makes: the student's go to results/eval/<name>/depthmaps/ and
DA3-GIANT's to <npz folder>/previews/teacher/. Useful when the npz files exist
but the PNGs are missing or from an older version of the script.

    PYTHONPATH=. python -m evaluation.render_depthmaps --name fastvit_sa24
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from evaluation.common import COMPARISONS, upright
from evaluation.evaluate import save_previews
from train.data import FisheyeToPinhole


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="model name, such as fastvit_sa24")
    parser.add_argument("--depth-dir", type=Path,
                        help="folder with <scene>.npz (default consistent_depthmaps/<name>)")
    parser.add_argument("--out", type=Path, help="results folder (default results/eval/<name>)")
    args = parser.parse_args()
    depth_dir = (args.depth_dir or Path("consistent_depthmaps") / args.name).expanduser()
    out = (args.out or Path("results/eval") / args.name).expanduser()
    files = sorted(depth_dir.glob("[0-9]*.npz"))
    if not files:
        raise SystemExit(f"FATAL: no <scene>.npz files in {depth_dir}")

    folders = {"student": out / "depthmaps", "teacher": depth_dir / "previews" / "teacher"}
    inside = None
    for npz in files:
        data = np.load(npz)
        gt = torch.from_numpy(data["gt"].astype(np.float32))
        if inside is None:
            inside = upright(FisheyeToPinhole(gt.shape[-1]).valid.bool())
        maps = {k: torch.from_numpy(data[k].astype(np.float32))
                for k in ("student", "teacher") if k in data.files}
        scales = {c: torch.from_numpy(data[f"{c}_scale"]) for c in COMPARISONS}
        save_previews(folders, int(npz.stem), data["frames"].tolist(), gt, maps, scales, inside)
        print(f"  scene {npz.stem} done", flush=True)
    print(f"Saved the student's depth maps in {folders['student']} and DA3-GIANT's in "
          f"{folders['teacher']}")


if __name__ == "__main__":
    main()
