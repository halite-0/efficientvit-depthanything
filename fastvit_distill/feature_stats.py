#!/usr/bin/env python3
"""
Calculate the mean and std of each DA3 feature channel on training images.

The student predicts features normalized with these values, so channels with
large values don't dominate the feature loss. This uses evenly spaced training
images and ignores areas outside the fisheye image. A GPU is required.

    python feature_stats.py --root ~/TinyML/data/ase_raw --out ~/TinyML/feature_stats.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from ase_dataset import ASEDataset, select_frames
from da3_teacher import DEFAULT_MODEL, DA3Teacher
from distill_loss import patch_weights
from fastvit_student import FastViTStudent


def load_feature_stats(path: Path, student: FastViTStudent, teacher_model: str,
                       out_layers: list[int]) -> dict:
    """
    Load saved statistics into the student, if they're for the same teacher.
    """
    stats = torch.load(path, map_location="cpu", weights_only=True)
    if stats["model"] != teacher_model or stats["out_layers"] != list(out_layers):
        raise ValueError(
            f"{path} is for {stats['model']} layers {stats['out_layers']}, but the "
            f"teacher is {teacher_model} with layers {list(out_layers)}")
    student.set_feature_stats(stats["mean"], stats["std"])
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True,
                        help="folder that contains the numbered scene folders")
    parser.add_argument("--out", type=Path, default=Path("feature_stats.pt"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--num-images", type=int, default=1960,
                        help="evenly spaced training images (0 = all)")
    parser.add_argument("--batch-size", type=int, default=49)
    parser.add_argument("--num-workers", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1 or min(args.num_images, args.num_workers) < 0:
        parser.error("--batch-size must be at least 1, and --num-images and "
                     "--num-workers can't be negative")
    if not torch.cuda.is_available():
        raise SystemExit("FATAL: no GPU found. Run this in a GPU session.")

    dataset = ASEDataset(args.root.expanduser(), split="train", load_depth=False)
    indices = select_frames(range(len(dataset)), args.num_images or None)
    scenes = {dataset.samples[i][0] for i in indices}
    loader = DataLoader(Subset(dataset, indices), batch_size=args.batch_size,
                        num_workers=args.num_workers, pin_memory=True)
    print(f"train: using {len(indices)} of {len(dataset)} images "
          f"from {len(scenes)} scenes", flush=True)

    device = torch.device("cuda")
    teacher = DA3Teacher(args.model).to(device)
    total_weight = torch.zeros((), dtype=torch.float64, device=device)
    sums: list[torch.Tensor] = []
    square_sums: list[torch.Tensor] = []

    for step, batch in enumerate(loader, start=1):
        features = teacher.encode(batch["image"].to(device, non_blocking=True))
        weights = patch_weights(batch["image_valid"].to(device)).flatten().double()
        if not sums:
            sums = [torch.zeros(f.shape[-1], dtype=torch.float64, device=device)
                    for f in features]
            square_sums = [torch.zeros_like(s) for s in sums]
        total_weight += weights.sum()
        for layer, feature in enumerate(features):
            # float64 keeps rounding errors small when adding millions of values.
            x = feature.flatten(0, 1).double()
            sums[layer] += weights @ x
            square_sums[layer] += weights @ x.square_()
        if step % 10 == 0 or step == len(loader):
            print(f"  {step}/{len(loader)} batches", flush=True)

    mean = torch.stack(sums) / total_weight
    variance = (torch.stack(square_sums) / total_weight - mean.square()).clamp(min=0)
    std = variance.sqrt()
    if not (torch.isfinite(mean).all() and torch.isfinite(std).all()):
        raise SystemExit("FATAL: the statistics have NaN or infinite values")

    print("\n== Feature std by channel ==")
    half = std.shape[1] // 2
    top = max(1, std.shape[1] // 100)
    for layer, layer_std, layer_variance in zip(teacher.out_layers, std, variance):
        share = layer_variance.topk(top).values.sum() / layer_variance.sum()
        print(f"layer {layer}: median std: first half={layer_std[:half].median().item():.3f}, "
              f"second half={layer_std[half:].median().item():.3f}  "
              f"all channels: min={layer_std.min().item():.2e}, "
              f"max={layer_std.max().item():.2f}  "
              f"top 1% of channels have {100 * share.item():.1f}% of the variance")
    print(f"channels with std below 1e-4: {int((std < 1e-4).sum())} of {std.numel()}")

    out = args.out.expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "mean": mean.float().cpu(),
        "std": std.float().cpu(),
        "model": args.model,
        "out_layers": list(teacher.out_layers),
        "num_images": len(indices),
        "num_scenes": len(scenes),
        "image_size": dataset.camera.size,
    }, out)
    print(f"\nFeature statistics saved to {out}")


if __name__ == "__main__":
    main()
