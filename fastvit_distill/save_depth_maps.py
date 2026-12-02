#!/usr/bin/env python3
"""
Save the student's depth map for each test image as its own PNG.

Each file is only the depth map, at the model's full size (700x700), named by
scene and frame, such as scene400_frame0012.png. It uses the same blue
colormap as make_figures.py: light is near and dark is far. Each image uses
the 2nd-98th percentile of its own depth as its color range. Areas outside the
fisheye image are gray, because the student wasn't trained there. A GPU that
supports bf16 is required.

    python save_depth_maps.py --root ~/TinyML/data/ase_400_409 --scenes 400-409 \\
        --frames first --max-frames 20 \\
        --checkpoint ~/TinyML/runs/sa12_10ep/best.pt --out ~/TinyML/eval/400-409/depth_maps

Also saves depth_ranges.csv, with each file's color range in DA3's depth scale,
which isn't meters. A color bar can be added later from it.

With --raw-fisheye, the images match the RepViT branch's render_depth.py, so
every student's images look the same: center-cropped raw fisheye frames, the
student's depth median-scaled to the ground truth, a color range of the 2nd-98th
percentile of the ground truth, every pixel colored, and files named
scene400_f0000000_<model>_student.png, plus manifest_student.json.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from ase_dataset import FRAME_SELECTIONS, MAX_FRAMES_PER_SCENE, ASEDataset
from da3_teacher import DA3Teacher
from evaluate import parse_scenes
from fastvit_student import FastViTStudent, fuse_for_inference
from make_figures import DEPTH_CMAP, INVALID_COLOR


def colorize(depth: np.ndarray, inside: np.ndarray) -> tuple[np.ndarray, float, float]:
    """
    Return an RGB image of the depth and its color range.
    """
    low, high = np.percentile(depth[inside], [2, 98])
    scaled = np.clip((depth - low) / max(high - low, 1e-6), 0, 1)
    rgb = (DEPTH_CMAP(scaled)[..., :3] * 255).round().astype(np.uint8)
    gray = [int(INVALID_COLOR[i:i + 2], 16) for i in (1, 3, 5)]
    rgb[~inside] = gray
    return rgb, float(low), float(high)


def colorize_like_repvit(depth: np.ndarray, gt: np.ndarray,
                         valid: np.ndarray) -> tuple[np.ndarray, float, float]:
    """
    Color the depth the way the RepViT branch does. Returns the image and its
    color range in meters.

    The prediction is median-scaled to the ground truth, and the color range is
    the ground truth's 2nd-98th percentile. Every pixel is colored.
    """
    low, high = np.percentile(gt[valid], [2, 98])
    scaled = depth * (np.median(gt[valid]) / max(float(np.median(depth[valid])), 1e-6))
    values = np.clip((scaled - low) / max(high - low, 1e-9), 0, 1)
    return (DEPTH_CMAP(values)[..., :3] * 255).round().astype(np.uint8), float(low), float(high)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True,
                        help="folder that contains only the test scenes")
    parser.add_argument("--scenes", type=parse_scenes, required=True,
                        help="expected scene IDs, such as 400-409 (stops if they don't match)")
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="best.pt saved by train.py")
    parser.add_argument("--out", type=Path, required=True, help="folder for the PNGs")
    parser.add_argument("--max-frames", type=int, default=MAX_FRAMES_PER_SCENE,
                        help="frames per scene (0 = all)")
    parser.add_argument("--frames", default="even", choices=FRAME_SELECTIONS,
                        help="evenly spaced frames, or the first ones in each scene")
    parser.add_argument("--batch-size", type=int, default=49)
    parser.add_argument("--head-chunk", type=int, default=4,
                        help="images sent through the depth head at a time")
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--raw-fisheye", action="store_true",
                        help="match the RepViT branch's images (see above)")
    parser.add_argument("--model-tag", default="fastvit_sa12",
                        help="model name in the --raw-fisheye file names")
    args = parser.parse_args()
    if min(args.batch_size, args.head_chunk) < 1 or min(args.max_frames, args.num_workers) < 0:
        parser.error("batch sizes must be at least 1, and --max-frames and --num-workers "
                     "can't be negative")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("FATAL: this needs a GPU that supports bf16, such as an L40S.")

    checkpoint = torch.load(args.checkpoint.expanduser(), map_location="cpu",
                            weights_only=True)
    settings = checkpoint["settings"]
    dataset = ASEDataset(args.root.expanduser(), split="all", size=settings["image_size"],
                         load_depth=args.raw_fisheye,
                         max_frames_per_scene=args.max_frames or None,
                         frame_selection=args.frames, raw_fisheye=args.raw_fisheye)
    scenes = sorted({sample[0] for sample in dataset.samples})
    if scenes != args.scenes:
        raise SystemExit(f"FATAL: expected scenes {args.scenes}, but found {scenes}")
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers,
                        pin_memory=True)
    print(f"{len(dataset)} images from {len(scenes)} scenes "
          f"(checkpoint update {checkpoint['step']})", flush=True)

    # only DA3's depth head is used, but loading the whole model checks its weights.
    teacher = DA3Teacher(settings["teacher"]).cuda()
    student = FastViTStudent(settings["student"], pretrained=False,
                             out_dim=2 * teacher.backbone.pretrained.embed_dim,
                             num_outputs=len(teacher.out_layers))
    student.load_state_dict(checkpoint["student"])
    student = fuse_for_inference(student.cuda())

    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    rows, manifest = [], {}
    with torch.no_grad():
        for batch in loader:
            images = batch["image"].cuda(non_blocking=True)
            height, width = images.shape[-2:]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                outputs = student(images)
            depth, _ = teacher.decode(student.denormalize(outputs), height, width,
                                      args.head_chunk)
            if not torch.isfinite(depth).all():
                raise SystemExit("FATAL: the student's depth has NaN or infinite values")
            depth, inside = depth.cpu().numpy(), batch["image_valid"].numpy()
            for i in range(images.shape[0]):
                scene, frame = batch["scene_id"][i].item(), batch["frame_id"][i].item()
                if args.raw_fisheye:
                    gt, valid = batch["depth"][i].numpy(), batch["depth_valid"][i].numpy()
                    if not valid.any():
                        raise SystemExit(f"FATAL: scene {scene}, frame {frame} has no valid depth")
                    name = f"scene{scene}_f{frame:07d}_{args.model_tag}_student.png"
                    rgb, low, high = colorize_like_repvit(depth[i], gt, valid)
                    # RepViT's manifest stores the range in ASE's millimeters.
                    manifest[name] = {"scene": str(scene), "frame": f"vignette{frame:07d}.jpg",
                                      "size": [rgb.shape[1], rgb.shape[0]],
                                      "color_range": [1000 * low, 1000 * high],
                                      "error_range": None, "median_scaled_to_gt": True}
                else:
                    name = f"scene{scene}_frame{frame:04d}.png"
                    rgb, low, high = colorize(depth[i], inside[i])
                Image.fromarray(rgb).save(out / name)
                rows.append({"file": name, "scene_id": scene, "frame_id": frame,
                             "near_color_depth": low, "far_color_depth": high})
            print(f"  {len(rows)}/{len(dataset)} saved", flush=True)

    if args.raw_fisheye:
        (out / "manifest_student.json").write_text(json.dumps(manifest, indent=1))
    with open(out / "depth_ranges.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {len(rows)} depth maps in {out}")


if __name__ == "__main__":
    main()
