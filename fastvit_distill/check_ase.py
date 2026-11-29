#!/usr/bin/env python3
"""
Check downloaded ASE scenes and the ASEDataset loader before training.

Prints the file layout, raw image and depth details, and camera calibration.
It then loads one batch and saves preview images. No GPU is needed.

    python check_ase.py --root ~/TinyML/data/ase_raw --out ~/TinyML/ase_check
"""

from __future__ import annotations

import argparse
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from ase_dataset import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    INVALID_DEPTH_MM,
    SPLITS,
    ASEDataset,
    depth_frames,
    list_scenes,
    load_depth_mm,
    rgb_frames,
    scene_split,
)


def check_layout(scenes: list[Path]) -> None:
    print("== Layout ==")
    first = scenes[0]
    print(f"scene {first.name} contents:")
    for path in sorted(first.iterdir()):
        if path.is_dir():
            names = sorted(p.name for p in path.iterdir())
            print(f"  {path.name}/  {len(names)} files, e.g. {names[:2]}")
        else:
            print(f"  {path.name}")

    print("frames per scene:")
    for scene in scenes:
        rgb, depth = set(rgb_frames(scene)), set(depth_frames(scene))
        status = "OK" if rgb and rgb == depth else "MISMATCH"
        print(f"  scene {scene.name:>6} [{scene_split(int(scene.name)):5}] "
              f"rgb={len(rgb)} depth={len(depth)} {status}")
    counts = Counter(scene_split(int(s.name)) for s in scenes)
    print("scenes per split:", {split: counts[split] for split in SPLITS})


def check_raw_frame(scene: Path, out: Path) -> None:
    print("\n== Raw frame ==")
    rgb, depth = rgb_frames(scene), depth_frames(scene)
    common = sorted(set(rgb) & set(depth))
    if not common:
        raise SystemExit(f"FATAL: no matching RGB and depth frames in scene {scene.name}. "
                         "Send the layout output above so the loader can be fixed.")
    frame_id = common[len(common) // 2]
    with Image.open(rgb[frame_id]) as img:
        print(f"rgb   : {rgb[frame_id].name}  size(W,H)={img.size}  mode={img.mode}")
        img.convert("RGB").save(out / "raw_rgb.png")

    values = load_depth_mm(depth[frame_id])
    print(f"depth : {depth[frame_id].name}  shape(H,W)={values.shape}  dtype={values.dtype}  "
          f"min={values.min()}  max={values.max()}")
    for value in INVALID_DEPTH_MM:
        print(f"  pixels equal to {value}: {100 * np.mean(values == value):.2f}%")
    usable = values[~np.isin(values, INVALID_DEPTH_MM)]
    if usable.size:
        low, mid, high = np.percentile(usable, [1, 50, 99])
        print(f"  ray distance (mm), 1/50/99th percentile: {low:.0f} / {mid:.0f} / {high:.0f}")


def check_calibration() -> None:
    print("\n== Calibration ==")
    from importlib.metadata import version

    from projectaria_tools.projects.ase import get_ase_rgb_calibration

    print("projectaria-tools", version("projectaria-tools"))
    calib = get_ase_rgb_calibration()
    print("image size (W,H):", calib.get_image_size())
    print("focal length    :", calib.get_focal_lengths())
    print("principal point :", calib.get_principal_point())
    print("full calibration:", calib)


def save_previews(item: dict, out: Path) -> None:
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    rgb = ((item["image"] * std + mean).clamp(0, 1) * 255).round().byte()
    rgb = rgb.permute(1, 2, 0).numpy()
    Image.fromarray(rgb).save(out / "loader_rgb.png")

    # near is bright, far is dark, and invalid pixels are black.
    depth, valid = item["depth"].numpy(), item["depth_valid"].numpy()
    shade = np.zeros(depth.shape, dtype=np.uint8)
    if valid.any():
        inverse = 1.0 / np.maximum(depth[valid], 1e-3)
        low, high = np.percentile(inverse, [2, 98])
        scaled = np.clip((inverse - low) / max(high - low, 1e-6), 0, 1)
        shade[valid] = (40 + 215 * scaled).astype(np.uint8)
    Image.fromarray(shade).save(out / "loader_depth.png")

    # object edges should line up in this blend if RGB and depth are aligned.
    blend = 0.5 * rgb + 0.5 * shade[..., None]
    Image.fromarray(blend.astype(np.uint8)).save(out / "loader_overlay.png")


def check_loader(args: argparse.Namespace, split: str, out: Path) -> None:
    print(f"\n== Loader ({split} split) ==")
    start = time.perf_counter()
    dataset = ASEDataset(args.root, split=split, size=args.size, focal=args.focal,
                         rotate_cw90=not args.no_rotate)
    print(f"{len(dataset)} frames, setup took {time.perf_counter() - start:.1f}s")
    print(f"pinhole: size={args.size}  focal={dataset.camera.focal:.2f}  "
          f"image coverage={100 * dataset.camera.valid.float().mean().item():.2f}%")

    start = time.perf_counter()
    item = dataset[len(dataset) // 2]
    print(f"one sample: scene {item['scene_id']}, frame {item['frame_id']}, "
          f"{time.perf_counter() - start:.3f}s")
    valid = item["depth_valid"]
    print(f"valid depth: {100 * valid.float().mean().item():.2f}%")
    if not valid.any():
        raise SystemExit("FATAL: the sample has no valid depth.")
    depth = item["depth"][valid]
    print(f"z-depth (m): min={depth.min().item():.3f}  median={depth.median().item():.3f}  "
          f"max={depth.max().item():.3f}")
    save_previews(item, out)

    batch = next(iter(DataLoader(dataset, batch_size=args.batch_size,
                                 num_workers=args.num_workers)))
    for key, value in batch.items():
        print(f"  batch[{key!r}]: {tuple(value.shape)} {value.dtype}")
    if not torch.isfinite(batch["image"]).all() or not torch.isfinite(batch["depth"]).all():
        raise SystemExit("FATAL: the batch contains NaN or infinite values.")
    print(f"  DA3 input: {tuple(batch['image'].unsqueeze(1).shape)}  (B, S=1, C, H, W)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True,
                        help="folder that contains the numbered scene folders")
    parser.add_argument("--out", type=Path, default=Path("ase_check"),
                        help="folder for preview images")
    parser.add_argument("--size", type=int, default=700)
    parser.add_argument("--focal", type=float, default=None,
                        help="pinhole focal length in pixels (smaller = wider view)")
    parser.add_argument("--no-rotate", action="store_true",
                        help="skip the 90-degree clockwise rotation")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    args.root = args.root.expanduser()
    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    scenes = list_scenes(args.root)
    if not scenes:
        raise SystemExit(f"FATAL: no numbered scene folders in {args.root}")

    check_layout(scenes)
    check_raw_frame(scenes[0], out)
    check_calibration()
    available = {scene_split(int(s.name)) for s in scenes}
    check_loader(args, next(split for split in SPLITS if split in available), out)
    print(f"\nAll checks finished. Now look at the preview images in {out}")


if __name__ == "__main__":
    main()
