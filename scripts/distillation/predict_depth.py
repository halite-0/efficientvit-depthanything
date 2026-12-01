#!/usr/bin/env python3
"""Generate depth maps on CPU with the distilled TinyViT-DA3 model.

    python scripts/distillation/predict_depth.py \
        --model results/distill/tinyvit_da3giant/tinyvit_da3_standalone.pt \
        --images path/to/img1.jpg path/to/img2.jpg ... \
        --out results/predict --threads 8

All images are processed as ONE multi-view scene (pass a single image for mono depth).
Writes <name>_depth.npy (relative depth, DA3 units) and <name>_depth.png (colourised).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

import kd_utils as K
from standalone import load_standalone


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="file written by evaluate.py --export")
    p.add_argument("--images", nargs="+", required=True)
    p.add_argument("--out", default="results/predict")
    p.add_argument("--process-res", type=int, default=0)
    p.add_argument("--threads", type=int, default=0)
    args = p.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    net, ck = load_standalone(args.model)
    res = args.process_res or ck.get("process_res", 504)
    from depth_anything_3.utils.io.input_processor import InputProcessor
    imgs, _, _ = InputProcessor()(args.images, None, None, res, "upper_bound_resize",
                                  num_workers=1, sequential=True)
    x = imgs.float()[None]  # [1,S,3,H,W]

    with torch.inference_mode():
        t = time.perf_counter()
        out = net(x, None, None, [], False, False, K.REF_VIEW_STRATEGY)
        dt = time.perf_counter() - t
    print(f"{x.shape[1]} view(s) at {tuple(x.shape[-2:])}: {dt*1000:.0f} ms on CPU "
          f"({torch.get_num_threads()} threads)")

    import cv2
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    depth = out.depth[0].float().numpy()
    inv = 1.0 / np.clip(depth, 1e-6, None)
    lo, hi = np.percentile(inv, 2), np.percentile(inv, 98)
    for path, d, iv in zip(args.images, depth, inv):
        stem = Path(path).stem
        np.save(out_dir / f"{stem}_depth.npy", d)
        x8 = (np.clip((iv - lo) / max(hi - lo, 1e-9), 0, 1) * 255).astype(np.uint8)
        cv2.imwrite(str(out_dir / f"{stem}_depth.png"), cv2.applyColorMap(x8, cv2.COLORMAP_INFERNO))
    print(f"Wrote {len(depth)} depth maps to {out_dir}")


if __name__ == "__main__":
    main()
