#!/usr/bin/env python3
"""
Open every selected ASE frame and look for bad files and missing-depth values.

Uses the same frames as ASEDataset. It fully decodes each RGB and depth file,
counts every raw depth value, and saves an example image for each value in
INVALID_DEPTH_MM that occurs. No GPU is needed.

    python scan_ase.py --root ~/TinyML/data/ase_raw --out ~/TinyML/ase_scan
"""

from __future__ import annotations

import argparse
import time
from collections import Counter
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

from ase_dataset import (
    INVALID_DEPTH_MM,
    MAX_FRAMES_PER_SCENE,
    SPLITS,
    depth_frames,
    list_scenes,
    load_depth_mm,
    load_rgb,
    rgb_frames,
    scene_split,
    select_frames,
)

NUM_VALUES = 65536  # number of possible uint16 values


def scan_scene(scene: Path, max_frames: int) -> dict:
    rgb, depth = rgb_frames(scene), depth_frames(scene)
    frame_ids = select_frames(rgb, max_frames)
    result = {
        "scene": scene,
        "frames": len(frame_ids),
        "histogram": np.zeros(NUM_VALUES, dtype=np.int64),
        "sizes": Counter(),
        "errors": [],
        # per value: (number of pixels, frame ID) for the frame with the most
        "worst": {value: (0, -1) for value in INVALID_DEPTH_MM},
        # per value: number of frames that contain it
        "frames_with": Counter(),
    }
    for frame_id in frame_ids:
        rgb_size = None
        try:
            rgb_size = tuple(load_rgb(rgb[frame_id]).shape[-2:])
        except (OSError, SyntaxError, ValueError) as exc:
            result["errors"].append(f"{rgb[frame_id]}: {exc!r}")

        if frame_id not in depth:
            result["errors"].append(f"{scene}: no depth for frame {frame_id}")
            continue
        try:
            values = load_depth_mm(depth[frame_id])
            if values.min() < 0 or values.max() >= NUM_VALUES:
                raise ValueError("depth values are outside the uint16 range")
        except (OSError, SyntaxError, ValueError) as exc:
            result["errors"].append(f"{depth[frame_id]}: {exc!r}")
            continue

        if rgb_size is not None and rgb_size != values.shape:
            result["errors"].append(
                f"{scene}, frame {frame_id}: rgb {rgb_size} != depth {values.shape}")
        result["sizes"][(rgb_size, values.shape, str(values.dtype))] += 1
        counts = np.bincount(values.ravel().astype(np.int64), minlength=NUM_VALUES)
        result["histogram"] += counts
        for value in INVALID_DEPTH_MM:
            count = int(counts[value])
            if count:
                result["frames_with"][value] += 1
                result["worst"][value] = max(result["worst"][value], (count, frame_id))
    return result


def find_spikes(histogram: np.ndarray, min_count: int = 1000, ratio: float = 20.0,
                radius: int = 5) -> list[int]:
    """
    Find depth values that are far more common than the values around them.

    Real depths vary smoothly, so a sharp spike could be another missing-depth
    value. It could also be a real flat surface, so check before masking it.
    """
    padded = np.pad(histogram.astype(np.float64), radius)
    window_sums = np.convolve(padded, np.ones(2 * radius + 1), mode="valid")
    neighbor_mean = (window_sums - histogram) / (2 * radius)
    is_spike = (histogram >= min_count) & (histogram > ratio * (neighbor_mean + 1))
    spikes = [int(v) for v in np.flatnonzero(is_spike) if v not in INVALID_DEPTH_MM]
    return sorted(spikes, key=lambda v: -histogram[v])


def print_histogram(histogram: np.ndarray) -> None:
    total = int(histogram.sum())
    print("\n== Raw depth values (whole fisheye frames) ==")
    for value in INVALID_DEPTH_MM:
        print(f"pixels equal to {value}: {histogram[value]} "
              f"({100 * histogram[value] / total:.4f}%)")

    usable = histogram.copy()
    usable[list(INVALID_DEPTH_MM)] = 0
    present = np.flatnonzero(usable)
    if present.size == 0:
        raise SystemExit("FATAL: no usable depth values found")
    cumulative = np.cumsum(usable)
    print(f"other values (mm): min={present[0]}  max={present[-1]}")
    for q in (0.1, 1, 50, 99, 99.9):
        value = int(np.searchsorted(cumulative, q / 100 * cumulative[-1]))
        print(f"  {q:>5}th percentile: {value}")
    for limit in (10_000, 20_000, 50_000):
        count = int(usable[limit + 1:].sum())
        print(f"  above {limit // 1000} m: {100 * count / total:.4f}% of all pixels")
    print("  smallest values (mm: pixels):", {int(v): int(usable[v]) for v in present[:5]})
    print("  largest values (mm: pixels) :", {int(v): int(usable[v]) for v in present[-5:]})

    spikes = find_spikes(histogram)
    print(f"unusual spikes: {len(spikes)}")
    for value in spikes[:10]:
        print(f"  {value} mm: {histogram[value]} pixels")


def save_example(scene: Path, frame_id: int, value: int, out: Path) -> Path:
    """
    Save the raw RGB next to a copy with pixels equal to value marked in red.
    """
    rgb = (load_rgb(rgb_frames(scene)[frame_id]) * 255).byte().permute(1, 2, 0).numpy()
    depth = load_depth_mm(depth_frames(scene)[frame_id])
    marked = rgb.copy()
    marked[depth == value] = (255, 0, 0)
    path = out / f"depth_{value}.png"
    Image.fromarray(np.concatenate([rgb, marked], axis=1)).save(path)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True,
                        help="folder that contains the numbered scene folders")
    parser.add_argument("--out", type=Path, default=Path("ase_scan"),
                        help="folder for example images")
    parser.add_argument("--max-frames", type=int, default=MAX_FRAMES_PER_SCENE,
                        help="frames per scene (the default matches ASEDataset)")
    parser.add_argument("--num-workers", type=int, default=8)
    args = parser.parse_args()
    if args.max_frames < 1 or args.num_workers < 1:
        parser.error("--max-frames and --num-workers must be at least 1")

    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    scenes = list_scenes(args.root.expanduser())
    if not scenes:
        raise SystemExit(f"FATAL: no numbered scene folders in {args.root}")

    histogram = np.zeros(NUM_VALUES, dtype=np.int64)
    sizes, frames_per_split, frames_with = Counter(), Counter(), Counter()
    errors: list[str] = []
    worst: dict[int, tuple[int, Path | None, int]] = {
        value: (0, None, -1) for value in INVALID_DEPTH_MM}

    print(f"scanning {len(scenes)} scenes with {args.num_workers} workers", flush=True)
    start = time.perf_counter()
    scan = partial(scan_scene, max_frames=args.max_frames)
    with Pool(args.num_workers) as pool:
        for done, result in enumerate(pool.imap(scan, scenes), start=1):
            histogram += result["histogram"]
            sizes += result["sizes"]
            frames_with += result["frames_with"]
            frames_per_split[scene_split(int(result["scene"].name))] += result["frames"]
            errors += result["errors"]
            for value, (count, frame_id) in result["worst"].items():
                if count > worst[value][0]:
                    worst[value] = (count, result["scene"], frame_id)
            if done % 20 == 0 or done == len(scenes):
                print(f"  {done}/{len(scenes)} scenes, "
                      f"{time.perf_counter() - start:.0f}s", flush=True)

    print("\n== Files ==")
    print("selected frames:", {split: frames_per_split[split] for split in SPLITS},
          "total:", sum(frames_per_split.values()))
    for (rgb_size, depth_size, dtype), count in sizes.most_common():
        print(f"rgb(H,W)={rgb_size}  depth(H,W)={depth_size} {dtype}: {count} frames")
    print(f"file errors: {len(errors)}")
    for error in errors[:20]:
        print("  ERROR", error)

    if not histogram.any():
        raise SystemExit("FATAL: no depth files could be read")
    print_histogram(histogram)

    print("\n== Examples ==")
    for value, (count, scene, frame_id) in worst.items():
        if scene is None:
            print(f"{value}: not found in any selected frame")
            continue
        print(f"{value}: in {frames_with[value]} frames; most in scene {scene.name}, "
              f"frame {frame_id} ({count} pixels)")
        try:
            print("  saved", save_example(scene, frame_id, value, out))
        except (OSError, SyntaxError, ValueError, KeyError, IndexError) as exc:
            print(f"  couldn't save an example: {exc!r}")

    if errors:
        raise SystemExit(f"\nFATAL: found {len(errors)} file errors")
    print("\nScan finished with no file errors.")


if __name__ == "__main__":
    main()
