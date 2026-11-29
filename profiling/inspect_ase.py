"""Quick look at an Aria Synthetic Environments (ASE) dataset: no DA3 / torch needed.

  python inspect_ase.py /home/joycequ/dataset/aria --scenes 3 --out ase_preview

Prints: scene count, frames per scene, RGB size/dtype, depth size/dtype/range,
trajectory columns. Saves a PNG per scene showing RGB | depth so you can SEE
whether images are fisheye / vignetted and whether depth looks sane.
Requires: pillow, numpy, matplotlib (all in requirements.txt).
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path, help="dir whose subfolders are scenes (e.g. .../aria)")
    ap.add_argument("--scenes", type=int, default=3)
    ap.add_argument("--frames", type=int, default=3, help="frames to preview per scene")
    ap.add_argument("--out", type=Path, default=Path("ase_preview"))
    args = ap.parse_args()

    scenes = sorted(p for p in args.root.iterdir() if p.is_dir())
    print(f"{len(scenes)} scene folders under {args.root} (first few: {[s.name for s in scenes[:5]]})")
    args.out.mkdir(parents=True, exist_ok=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for sc in scenes[: args.scenes]:
        rgbs = sorted((sc / "rgb").glob("*"))
        deps = sorted((sc / "depth").glob("*"))
        print(f"\n== scene {sc.name}: {len(rgbs)} rgb, {len(deps)} depth files")
        print(f"   rgb names:   {[p.name for p in rgbs[:2]]} ... {rgbs[-1].name if rgbs else ''}")
        print(f"   depth names: {[p.name for p in deps[:2]]} ... {deps[-1].name if deps else ''}")
        traj = sc / "trajectory.csv"
        if traj.exists():
            with open(traj) as f:
                rows = list(csv.reader(f))
            print(f"   trajectory.csv: {len(rows)-1} rows; columns = {rows[0]}")
        if not rgbs or not deps:
            continue

        idx = np.linspace(0, min(len(rgbs), len(deps)) - 1, args.frames).round().astype(int)
        fig, axes = plt.subplots(2, args.frames, figsize=(4 * args.frames, 8), squeeze=False)
        for c, i in enumerate(idx):
            im = Image.open(rgbs[i])
            d = np.array(Image.open(deps[i]))
            print(f"   frame {i}: rgb {im.size} mode={im.mode} | depth {d.shape} dtype={d.dtype} "
                  f"min={d.min()} max={d.max()} nonzero={np.count_nonzero(d)/d.size:.0%}")
            axes[0, c].imshow(im); axes[0, c].set_title(f"rgb {rgbs[i].name}", fontsize=8)
            axes[1, c].imshow(d, cmap="turbo"); axes[1, c].set_title(f"depth {deps[i].name}", fontsize=8)
            for r in (0, 1):
                axes[r, c].axis("off")
        fig.tight_layout()
        fig.savefig(args.out / f"scene_{sc.name}.png", dpi=110)
        plt.close(fig)
    print(f"\nPreviews saved to {args.out}/ -- open them and check for fisheye distortion / dark corners.")


if __name__ == "__main__":
    main()
