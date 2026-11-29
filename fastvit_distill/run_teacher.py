#!/usr/bin/env python3
"""
Run the single-view DA3 teacher on ASE.

Reports feature shapes and scales, encoder and depth-head speed and memory,
depth scale and accuracy, then saves a preview. Run a small test first:

    python run_teacher.py --root ~/TinyML/data/ase_raw --out ~/TinyML/teacher_test

Use --num-images 0 to run the whole split.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Subset

from ase_dataset import IMAGENET_MEAN, IMAGENET_STD, ASEDataset, select_frames
from da3_teacher import DEFAULT_MODEL, DA3Teacher
from depth_metrics import ALIGNMENTS, image_metrics, median_scale

GIB = 2**30


def count_params(module: torch.nn.Module) -> float:
    """
    Return the number of parameters in millions.
    """
    return sum(p.numel() for p in module.parameters()) / 1e6


def timed(function):
    """
    Run a GPU function. Return its result, time (s) and peak memory (GiB).

    Peak memory includes everything on the GPU, such as the model weights.
    """
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = function()
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    return result, seconds, torch.cuda.max_memory_allocated() / GIB


def print_features(teacher: DA3Teacher, features: list[torch.Tensor]) -> None:
    print("\n== Teacher features ==")
    for layer, feature in zip(teacher.out_layers, features):
        if not torch.isfinite(feature).all():
            raise SystemExit(f"FATAL: layer {layer} has NaN or infinite values")
        half = feature.shape[-1] // 2
        first, second = feature[..., :half], feature[..., half:]
        print(f"layer {layer}: {tuple(feature.shape)} {feature.dtype}  "
              f"first half mean={first.mean().item():.3f} std={first.std().item():.3f}  "
              f"second half mean={second.mean().item():.3f} std={second.std().item():.3f}")


def check_independence(teacher: DA3Teacher, images: torch.Tensor,
                       features: list[torch.Tensor]) -> None:
    """
    Check that an image's features don't depend on the rest of its batch.

    Small numerical differences are normal in mixed precision.
    """
    alone = teacher.encode(images[:1])
    print("\n== Batched vs. alone (first image) ==")
    for layer, batched, single in zip(teacher.out_layers, features, alone):
        cosine = F.cosine_similarity(batched[:1], single, dim=-1)
        print(f"layer {layer}: cosine similarity mean={cosine.mean().item():.5f} "
              f"min={cosine.min().item():.5f}")


def shade_depth(depth: np.ndarray, valid: np.ndarray, low: float, high: float) -> np.ndarray:
    """
    Make a grayscale image: near is bright, far is dark, and invalid is black.
    """
    scaled = np.clip((1.0 / np.maximum(depth, 1e-3) - low) / max(high - low, 1e-6), 0, 1)
    gray = np.where(valid, 40 + 215 * scaled, 0).astype(np.uint8)
    return np.repeat(gray[..., None], 3, axis=2)


def preview_row(image: torch.Tensor, pred: torch.Tensor, gt: torch.Tensor,
                valid: torch.Tensor) -> np.ndarray:
    """
    Return RGB, the median-scaled prediction and ground truth side by side.
    """
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    rgb = ((image.cpu() * std + mean).clamp(0, 1) * 255).round().byte()
    rgb = rgb.permute(1, 2, 0).numpy()

    scaled = (pred * median_scale(pred, gt, valid)).cpu().numpy()
    gt_np, valid_np = gt.cpu().numpy(), valid.cpu().numpy()
    # both depth maps use the same brightness range, so they can be compared.
    low, high = np.percentile(1.0 / gt_np[valid_np], [2, 98])
    return np.concatenate([rgb, shade_depth(scaled, valid_np, low, high),
                           shade_depth(gt_np, valid_np, low, high)], axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True,
                        help="folder that contains the numbered scene folders")
    parser.add_argument("--out", type=Path, default=Path("teacher_test"))
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help="Hugging Face model ID or local folder")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--num-images", type=int, default=49,
                        help="evenly spaced images from the split (0 = all)")
    parser.add_argument("--batch-size", type=int, default=49)
    parser.add_argument("--head-chunk", type=int, default=4,
                        help="images sent through the depth head at a time")
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--previews", type=int, default=4)
    args = parser.parse_args()
    if min(args.batch_size, args.head_chunk) < 1:
        parser.error("--batch-size and --head-chunk must be at least 1")
    if min(args.num_images, args.num_workers, args.previews) < 0:
        parser.error("--num-images, --num-workers and --previews can't be negative")
    if not torch.cuda.is_available():
        raise SystemExit("FATAL: no GPU found. Run this in a GPU session.")

    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    gpu = torch.cuda.get_device_properties(0)
    print(f"gpu: {gpu.name} ({gpu.total_memory / GIB:.0f} GiB)  torch: {torch.__version__}")

    dataset = ASEDataset(args.root.expanduser(), split=args.split)
    indices = select_frames(range(len(dataset)), args.num_images or None)
    loader = DataLoader(Subset(dataset, indices), batch_size=args.batch_size,
                        num_workers=args.num_workers, pin_memory=True)
    print(f"{args.split}: using {len(indices)} of {len(dataset)} images, "
          f"batch size {args.batch_size}", flush=True)

    start = time.perf_counter()
    teacher = DA3Teacher(args.model).to(device)
    print(f"loaded {args.model} in {time.perf_counter() - start:.0f}s: "
          f"encoder {count_params(teacher.backbone):.1f}M params, "
          f"depth head {count_params(teacher.head):.1f}M params", flush=True)

    # spread the previews over the selected images.
    preview_at = set(select_frames(range(len(indices)), args.previews)) if args.previews else set()
    rows: list[np.ndarray] = []
    scores: dict[str, list[dict[str, float]]] = {align: [] for align in ALIGNMENTS}
    scales: list[float] = []
    encode_s = decode_s = encode_gib = decode_gib = 0.0
    seen = skipped = 0

    for step, batch in enumerate(loader):
        images = batch["image"].to(device, non_blocking=True)
        gt = batch["depth"].to(device, non_blocking=True)
        valid = batch["depth_valid"].to(device, non_blocking=True)
        height, width = images.shape[-2:]

        try:
            with torch.no_grad():
                if step == 0:
                    # this untimed run leaves GPU startup costs out of the results.
                    teacher.decode(teacher.encode(images[:1]), height, width,
                                   full_head=True)
                features, seconds, peak = timed(lambda: teacher.encode(images))
                encode_s, encode_gib = encode_s + seconds, max(encode_gib, peak)
                if step == 0:
                    print_features(teacher, features)
                    check_independence(teacher, images, features)
                (depth, _), seconds, peak = timed(
                    lambda: teacher.decode(features, height, width, args.head_chunk,
                                           full_head=True))
                decode_s, decode_gib = decode_s + seconds, max(decode_gib, peak)
        except torch.cuda.OutOfMemoryError as exc:
            raise SystemExit(f"FATAL: out of GPU memory. Try a smaller --batch-size, or a "
                             f"smaller --head-chunk if the depth head failed.\n{exc}")
        del features
        if not torch.isfinite(depth).all():
            raise SystemExit("FATAL: predicted depth has NaN or infinite values")

        for i in range(images.shape[0]):
            position = seen + i
            if not valid[i].any():
                skipped += 1
                continue
            scales.append(median_scale(depth[i], gt[i], valid[i]))
            for align in ALIGNMENTS:
                scores[align].append(image_metrics(depth[i], gt[i], valid[i], align))
            if position in preview_at:
                rows.append(preview_row(images[i], depth[i], gt[i], valid[i]))
        seen += images.shape[0]
        if len(loader) > 1:
            print(f"  {seen}/{len(indices)} images", flush=True)

    if not scales:
        raise SystemExit("FATAL: none of the images had valid depth")

    print("\n== Speed and memory ==")
    print(f"encoder   : {1000 * encode_s / seen:7.1f} ms/image, peak {encode_gib:.1f} GiB")
    print(f"depth head: {1000 * decode_s / seen:7.1f} ms/image, peak {decode_gib:.1f} GiB "
          f"(chunks of {args.head_chunk})")

    print("\n== Depth scale (ground-truth median / predicted median) ==")
    low, mid, high = np.percentile(scales, [5, 50, 95])
    print(f"5/50/95th percentile: {low:.3f} / {mid:.3f} / {high:.3f}")

    print(f"\n== Accuracy ({len(scales)} images scored, {skipped} skipped) ==")
    averages = {align: {name: float(np.mean([r[name] for r in results]))
                        for name in results[0]}
                for align, results in scores.items()}
    for align, m in averages.items():
        print(f"align={align:6}: AbsRel={m['abs_rel']:.4f}  "
              f"RMSE={m['rmse']:.4f} m  delta1={m['delta1']:.4f}")

    if rows:
        Image.fromarray(np.concatenate(rows, axis=0)).save(out / "teacher_preview.png")
    with open(out / "teacher_results.json", "w") as f:
        json.dump({
            "model": args.model,
            "gpu": gpu.name,
            "split": args.split,
            "images": seen,
            "images_scored": len(scales),
            "image_size": [height, width],
            "batch_size": args.batch_size,
            "head_chunk": args.head_chunk,
            "encoder_params_m": count_params(teacher.backbone),
            "head_params_m": count_params(teacher.head),
            "encoder_ms_per_image": 1000 * encode_s / seen,
            "head_ms_per_image": 1000 * decode_s / seen,
            "encoder_peak_gib": encode_gib,
            "head_peak_gib": decode_gib,
            "scale_p5_p50_p95": [float(low), float(mid), float(high)],
            "metrics": averages,
        }, f, indent=2)
    print(f"\nTeacher run finished. Results are in {out}")


if __name__ == "__main__":
    main()
