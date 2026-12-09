"""Rebuild the rectified test inputs and ground-truth depth maps (blue map) for scenes 400-409, frames 0-19."""
import sys
from pathlib import Path
import numpy as np, torch
from PIL import Image
from evaluation.common import TestSet
from evaluation.evaluate import colorize
from train.data import IMAGENET_MEAN, IMAGENET_STD
torch.set_num_threads(4)
ranges = ["scene,frame,lo_m,hi_m"]            # per-frame color range of the depth maps (ground truth 2nd-98th percentile), for the grid scales
out = Path(sys.argv[1]); (out / "inputs").mkdir(parents=True, exist_ok=True); (out / "gt").mkdir(parents=True, exist_ok=True)
test = TestSet(Path.home() / "orcd/scratch/ase_400-409")
for scene in range(400, 410):
    images, gt = test.scene_frames(scene)
    for i, frame in enumerate(test.frames[scene]):
        g = gt[i]; valid = g > 0
        lo, hi = torch.quantile(g[valid].float(), torch.tensor([0.02, 0.98])).tolist()
        ranges.append(f"{scene},{frame},{lo:.4f},{hi:.4f}")
        rgb = (images[i] * IMAGENET_STD + IMAGENET_MEAN).clamp(0, 1).permute(1, 2, 0).numpy()
        Image.fromarray((rgb * 255).round().astype(np.uint8)).save(out / "inputs" / f"{scene}_{frame}.jpg", quality=95)
        Image.fromarray(colorize(g, lo, hi, valid)).save(out / "gt" / f"{scene}_{frame}.png")
    print("scene", scene, flush=True)
(out / "depth_range.csv").write_text("\n".join(ranges) + "\n")
