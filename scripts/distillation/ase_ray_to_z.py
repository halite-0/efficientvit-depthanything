#!/usr/bin/env python3
"""Build the per-pixel cos(theta) map that converts ASE ray-distance depth to Z-depth.

ASE depth PNGs store distance along each pixel's ray (mm). DA3 predicts Z-depth
(distance along the optical axis). For a pixel whose ray makes angle theta with the
optical axis:

    z = r * cos(theta),   cos(theta) = ray_z / ||ray||

On Aria's RGB fisheye theta depends on the lens model, so we unproject every pixel
with the official ASE RGB calibration. All ASE scenes share this one simulated camera,
so the map is built once (704x704) and reused.

Needs:  pip install projectaria-tools      (only for building the map, not for eval)

    python scripts/distillation/ase_ray_to_z.py --out results/ase_rgb_cos_theta.npy
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def build_cos_map() -> np.ndarray:
    from projectaria_tools.projects import ase

    calib = ase.get_ase_rgb_calibration()
    w, h = (int(x) for x in calib.get_image_size())
    unproject = getattr(calib, "unproject_no_checks", None) or calib.unproject
    cos = np.full((h, w), np.nan, np.float32)
    for v in range(h):
        for u in range(w):
            ray = unproject(np.array([u, v], dtype=np.float64))
            if ray is None:
                continue  # outside the lens' valid field of view
            ray = np.asarray(ray, dtype=np.float64).reshape(-1)
            n = np.linalg.norm(ray)
            if n > 0 and ray[2] > 0:
                cos[v, u] = ray[2] / n
    return cos


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/ase_rgb_cos_theta.npy")
    args = p.parse_args()

    cos = build_cos_map()
    h, w = cos.shape
    valid = np.isfinite(cos)
    theta = np.degrees(np.arccos(np.clip(cos[valid], -1, 1)))
    print(f"map {w}x{h} | valid pixels {valid.mean():.1%}")
    print(f"cos at centre {cos[h // 2, w // 2]:.4f} (should be ~1.0)")
    print(f"cos at mid-left edge {cos[h // 2, 0]:.4f} | top-left corner {cos[0, 0]:.4f}")
    print(f"theta: max {theta.max():.1f} deg, 95th pct {np.percentile(theta, 95):.1f} deg")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, cos)
    try:
        import cv2
        vis = (np.nan_to_num(cos, nan=0.0) * 255).astype(np.uint8)
        cv2.imwrite(str(out.with_suffix(".png")), cv2.applyColorMap(vis, cv2.COLORMAP_VIRIDIS))
    except Exception:
        pass
    print(f"saved {out} (+ .png preview)")


if __name__ == "__main__":
    main()
