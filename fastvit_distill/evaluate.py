#!/usr/bin/env python3
"""
Compare a trained student with DA3 on a whole ASE split.

Both models use the same images and the same depth-only head. The student is
fused first, as in the speed tests. Save the test split for the final
comparison, after all decisions have been made. A GPU that supports bf16 is
required.

    python evaluate.py --root ~/TinyML/data/ase_raw \\
        --checkpoint ~/TinyML/runs/sa12_10ep/best.pt --out ~/TinyML/eval/sa12_10ep_val

For a separate test folder, use --split all to include every scene in it. Use
--scenes to make sure the folder has exactly the scenes you expect.

Files saved in <out>:
    results.json   average metrics
    per_image.csv  metrics for each image
    examples.npz   example images and depth maps for make_figures.py
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from ase_dataset import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    FRAME_SELECTIONS,
    MAX_FRAMES_PER_SCENE,
    ASEDataset,
    select_frames,
)
from da3_teacher import DA3Teacher
from depth_metrics import image_metrics, median_scale
from fastvit_student import FastViTStudent, fuse_for_inference

METRICS = ("abs_rel", "rmse", "delta1")
COMPARISONS = {
    "student_vs_gt": "student vs. ground truth",
    "da3_vs_gt": "DA3 vs. ground truth",
    "student_vs_da3": "student vs. DA3",
    "student_vs_da3_unscaled": "student vs. DA3 (no median scaling)",
}
# examples are chosen by the student's error, from low to high, so they show
# typical and bad results as well as good ones.
EXAMPLE_PERCENTILES = (5, 25, 50, 75, 95, 100)
# largest allowed AbsRel difference from the validation score in the checkpoint.
CHECK_TOLERANCE = 5e-4


@torch.no_grad()
def predict(student: FastViTStudent, teacher: DA3Teacher, images: torch.Tensor,
            head_chunk: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Return the student's depth and DA3's depth, both [B, H, W] and unscaled.
    """
    height, width = images.shape[-2:]
    da3_depth, _ = teacher.decode(teacher.encode(images), height, width, head_chunk)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        outputs = student(images)
    depth, _ = teacher.decode(student.denormalize(outputs), height, width, head_chunk)
    for name, value in (("student", depth), ("DA3", da3_depth)):
        if not torch.isfinite(value).all():
            raise SystemExit(f"FATAL: the {name} depth has NaN or infinite values")
    return depth, da3_depth


def score_image(depth: torch.Tensor, da3_depth: torch.Tensor, inside: torch.Tensor,
                gt: torch.Tensor, gt_valid: torch.Tensor) -> dict[str, float]:
    """
    Score one image. Comparisons with ground truth are left out if it has none.
    """
    results = {
        "student_vs_da3": image_metrics(depth, da3_depth, inside),
        "student_vs_da3_unscaled": image_metrics(depth, da3_depth, inside, align="none"),
    }
    if gt_valid.any():
        results["student_vs_gt"] = image_metrics(depth, gt, gt_valid)
        results["da3_vs_gt"] = image_metrics(da3_depth, gt, gt_valid)
    return {f"{comparison}_{metric}": value for comparison, values in results.items()
            for metric, value in values.items()}


def average(rows: list[dict], name: str) -> float:
    return float(np.mean([row[name] for row in rows if name in row]))


def choose_examples(rows: list[dict]) -> list[tuple[int, dict]]:
    """
    Choose the image at each percentile of the student's AbsRel.
    """
    ranked = sorted((row for row in rows if "student_vs_gt_abs_rel" in row),
                    key=lambda row: row["student_vs_gt_abs_rel"])
    return [(p, ranked[round(p / 100 * (len(ranked) - 1))]) for p in EXAMPLE_PERCENTILES]


def save_examples(path: Path, dataset: ASEDataset, examples: list[tuple[int, dict]],
                  student: FastViTStudent, teacher: DA3Teacher, head_chunk: int) -> None:
    """
    Run the example images again, then save their RGB and depth maps in meters.

    Both predictions are scaled to match the ground-truth median.
    """
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    saved: dict[str, list] = {name: [] for name in (
        "rgb", "gt", "valid", "student", "da3", "percentile", "scene_id", "frame_id",
        "student_abs_rel", "da3_abs_rel")}
    for percentile, row in examples:
        item = dataset[row["index"]]
        depth, da3_depth = predict(student, teacher, item["image"][None].cuda(), head_chunk)
        gt, valid = item["depth"], item["depth_valid"]
        for name, value in (("student", depth[0].cpu()), ("da3", da3_depth[0].cpu())):
            scaled = value * median_scale(value, gt, valid)
            saved[name].append(scaled.numpy().astype(np.float32))
        rgb = ((item["image"] * std + mean).clamp(0, 1) * 255).round().byte()
        saved["rgb"].append(rgb.permute(1, 2, 0).numpy())
        saved["gt"].append(gt.numpy())
        saved["valid"].append(valid.numpy())
        saved["percentile"].append(percentile)
        saved["scene_id"].append(row["scene_id"])
        saved["frame_id"].append(row["frame_id"])
        saved["student_abs_rel"].append(row["student_vs_gt_abs_rel"])
        saved["da3_abs_rel"].append(row["da3_vs_gt_abs_rel"])
    np.savez_compressed(path, **{name: np.stack(values) for name, values in saved.items()})


def parse_scenes(text: str) -> list[int]:
    """
    Convert a range such as "400-409" to a list of scene IDs.
    """
    first, last = (int(value) for value in text.split("-"))
    if last < first:
        raise ValueError("the last scene must come after the first")
    return list(range(first, last + 1))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True,
                        help="folder that contains the numbered scene folders")
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="best.pt saved by train.py")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", default="val", choices=["val", "test", "all"])
    parser.add_argument("--scenes", type=parse_scenes,
                        help="expected scene IDs, such as 400-409 (stops if they don't match)")
    parser.add_argument("--max-frames", type=int, default=MAX_FRAMES_PER_SCENE,
                        help="frames per scene (0 = all)")
    parser.add_argument("--frames", default="even", choices=FRAME_SELECTIONS,
                        help="evenly spaced frames, or the first ones in each scene")
    parser.add_argument("--label", help="name for the figures (default: the split)")
    parser.add_argument("--raw-fisheye", action="store_true",
                        help="evaluate like the RepViT branch: center-cropped raw fisheye "
                             "frames and raw ray-distance depth, instead of pinhole z-depth")
    parser.add_argument("--batch-size", type=int, default=49)
    parser.add_argument("--head-chunk", type=int, default=4,
                        help="images sent through the depth head at a time")
    parser.add_argument("--num-workers", type=int, default=8)
    args = parser.parse_args()
    if min(args.batch_size, args.head_chunk) < 1 or min(args.num_workers, args.max_frames) < 0:
        parser.error("batch sizes must be at least 1, and --num-workers and --max-frames "
                     "can't be negative")
    if args.raw_fisheye and args.split == "val":
        parser.error("--raw-fisheye can't check the training score, which used pinhole images")
    if args.split == "all" and args.scenes is None:
        parser.error("--split all needs --scenes, so training scenes aren't included by mistake")
    if args.split == "val" and (args.max_frames, args.frames) != (MAX_FRAMES_PER_SCENE, "even"):
        parser.error("--split val needs the default --max-frames and --frames to check "
                     "the training score")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("FATAL: this needs a GPU that supports bf16, such as an L40S.")

    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(args.checkpoint.expanduser(), map_location="cpu",
                            weights_only=True)
    settings = checkpoint["settings"]
    print(f"gpu: {torch.cuda.get_device_name()}  torch: {torch.__version__}")
    print(f"checkpoint: {args.checkpoint} (update {checkpoint['step']})")

    dataset = ASEDataset(args.root.expanduser(), split=args.split,
                         size=settings["image_size"],
                         max_frames_per_scene=args.max_frames or None,
                         frame_selection=args.frames, raw_fisheye=args.raw_fisheye)
    scenes = sorted({sample[0] for sample in dataset.samples})
    if args.scenes is not None and scenes != args.scenes:
        raise SystemExit(f"FATAL: expected scenes {args.scenes}, but found {scenes}")
    loader = DataLoader(dataset, batch_size=args.batch_size,
                        num_workers=args.num_workers, pin_memory=True)
    print(f"{args.split}: {len(dataset)} images from {len(scenes)} scenes, "
          f"batch size {args.batch_size}", flush=True)

    teacher = DA3Teacher(settings["teacher"]).cuda()
    student = FastViTStudent(settings["student"], pretrained=False,
                             out_dim=2 * teacher.backbone.pretrained.embed_dim,
                             num_outputs=len(teacher.out_layers))
    # this also restores the feature statistics.
    student.load_state_dict(checkpoint["student"])
    student = fuse_for_inference(student.cuda())

    rows: list[dict] = []
    for step, batch in enumerate(loader):
        images = batch["image"].cuda(non_blocking=True)
        inside = batch["image_valid"].cuda(non_blocking=True)
        gt = batch["depth"].cuda(non_blocking=True)
        gt_valid = batch["depth_valid"].cuda(non_blocking=True)
        depth, da3_depth = predict(student, teacher, images, args.head_chunk)
        for i in range(images.shape[0]):
            # the loader isn't shuffled, so this is also the dataset index.
            rows.append({"index": len(rows), "scene_id": batch["scene_id"][i].item(),
                         "frame_id": batch["frame_id"][i].item(),
                         **score_image(depth[i], da3_depth[i], inside[i], gt[i], gt_valid[i])})
        if (step + 1) % 10 == 0 or len(rows) == len(dataset):
            print(f"  {len(rows)}/{len(dataset)} images", flush=True)

    num_gt = sum("student_vs_gt_abs_rel" in row for row in rows)
    if num_gt == 0:
        raise SystemExit("FATAL: none of the images had valid depth")
    print(f"\n== Accuracy ({args.split}, {len(rows)} images, {num_gt} with ground truth) ==")
    averages = {comparison: {metric: average(rows, f"{comparison}_{metric}")
                             for metric in METRICS} for comparison in COMPARISONS}
    for comparison, label in COMPARISONS.items():
        m = averages[comparison]
        # distances are only in meters when compared with ground truth.
        unit = " m" if comparison.endswith("_gt") else ""
        print(f"{label}: AbsRel={m['abs_rel']:.4f}  RMSE={m['rmse']:.4f}{unit}  "
              f"delta1={m['delta1']:.4f}")
    print("(RMSE against DA3 uses DA3's own depth scale, not meters)")

    check = None
    if args.split == "val":
        # train.py validated on this same subset, so the scores should match.
        subset = select_frames(range(len(rows)), settings["val_images"])
        expected = checkpoint["val"]["vs_teacher_abs_rel"]
        actual = average([rows[i] for i in subset], "student_vs_da3_abs_rel")
        check = {"images": len(subset), "training": expected, "now": actual,
                 "passed": abs(actual - expected) < CHECK_TOLERANCE}
        print(f"\n== Same score as during training ({len(subset)} images) ==\n"
              f"AbsRel against DA3: training={expected:.5f}  now={actual:.5f}  "
              f"{'PASS' if check['passed'] else 'FAIL'}")

    with open(out / "results.json", "w") as f:
        json.dump({
            "checkpoint": str(args.checkpoint), "step": checkpoint["step"],
            "teacher": settings["teacher"], "student": settings["student"],
            "split": args.split, "label": args.label or args.split,
            "scenes": scenes, "max_frames_per_scene": args.max_frames or None,
            "frame_selection": args.frames,
            "images": len(rows), "images_with_gt": num_gt,
            "image_size": settings["image_size"], "fused": True,
            "geometry": ("raw fisheye, center crop, ray distance (RepViT branch)"
                         if args.raw_fisheye else "pinhole, rotated upright, z-depth"),
            "head": "depth-only", "metrics": averages, "training_check": check,
        }, f, indent=2)
    fields = ["index", "scene_id", "frame_id",
              *(f"{comparison}_{metric}" for comparison in COMPARISONS for metric in METRICS)]
    with open(out / "per_image.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(rows)
    save_examples(out / "examples.npz", dataset, choose_examples(rows), student, teacher,
                  args.head_chunk)

    if check is not None and not check["passed"]:
        raise SystemExit("FATAL: the score doesn't match training. The results were saved, "
                         "but don't use them until this is fixed.")
    print(f"\nEvaluation finished. Results are in {out}")


if __name__ == "__main__":
    main()
