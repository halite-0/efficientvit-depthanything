#!/usr/bin/env python3
"""
Save the ASE camera mapping so ASEDataset works without projectaria_tools.

DA3 and projectaria_tools need different versions of moviepy, so they can't
share an environment. Run this once in the Aria environment for each image
size and focal length you use:

    python make_calibration.py --size 700
"""

from __future__ import annotations

import argparse

import torch

from ase_dataset import PATCH_SIZE, FisheyeToPinhole, calibration_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", type=int, default=700)
    parser.add_argument("--focal", type=float, default=None,
                        help="pinhole focal length in pixels (default: scaled native)")
    args = parser.parse_args()
    if args.size <= 0 or args.size % PATCH_SIZE:
        parser.error(f"--size must be a positive multiple of {PATCH_SIZE}")

    # always recalculate, even if there's already a saved file.
    camera = FisheyeToPinhole(args.size, args.focal, use_saved=False)
    path = calibration_path(args.size, args.focal)
    camera.save(path)

    # reload the file to make sure it gives exactly the same mapping.
    loaded = FisheyeToPinhole(args.size, args.focal)
    same = (
        (loaded.src_w, loaded.src_h, loaded.focal)
        == (camera.src_w, camera.src_h, camera.focal)
        and torch.equal(loaded.grid, camera.grid)
        and torch.equal(loaded.valid, camera.valid)
        and torch.equal(loaded.ray_to_z, camera.ray_to_z)
    )
    if not same:
        raise SystemExit(f"FATAL: {path} doesn't match the calculated mapping")

    print(f"source={camera.src_w}x{camera.src_h}  size={camera.size}  "
          f"focal={camera.focal:.2f}  "
          f"image coverage={100 * camera.valid.float().mean().item():.2f}%")
    print(f"Saved and verified {path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
