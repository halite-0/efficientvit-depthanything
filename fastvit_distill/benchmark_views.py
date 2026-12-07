#!/usr/bin/env python3
"""
Time DA3 and the student on one scene with 1, 2, 4, 8 and 16 views, then plot it.

This matches the RepViT branch's view sweep (eval_stage1.py --lat-mode views):
the first N frames of one scene go into DA3 together as [1, N, 3, H, W], so
DA3's cross-view attention runs, and its cost grows faster than N. The student
encodes each view on its own. Both models share the same frozen depth head,
which runs once per view. Images are raw fisheye center crops (700x700), like
the RepViT branch's. Times don't include loading images.

    python benchmark_views.py --device cpu --threads 8 \\
        --root ~/TinyML/data/ase_400_409 --scene 400 \\
        --checkpoint ~/TinyML/runs/sa12_10ep/best.pt \\
        --out ~/TinyML/eval/400-409_views/views_cpu.json

Saves the JSON, a CSV like RepViT's latency_*_scaling.csv, and views_<device>.png
next to them. --plot-only redraws the figure from an existing JSON.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

import torch

from benchmark_cpu import cpu_name
from benchmark_speed import timed

PARTS = ("teacher_encoder", "student_encoder", "depth_only_head", "full_head")


@torch.no_grad()
def time_scene(student, teacher, views: torch.Tensor, head_chunk: int) -> dict[str, float]:
    """
    Time each part once for one scene of views [N, 3, H, W]. Return times in ms.
    """
    device, (height, width) = views.device, views.shape[-2:]
    use_bf16 = device.type == "cuda"

    def run_teacher() -> list[torch.Tensor]:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            # [1, N, 3, H, W]: one scene, so the views attend to each other.
            outputs, _ = teacher.backbone(views[None], cam_token=None, export_feat_layers=[])
        return [patches[0].float() for patches, _ in outputs]

    def run_student() -> list[torch.Tensor]:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            outputs = student(views)
        return student.denormalize(outputs)

    times = {}
    features, times["teacher_encoder"], _ = timed(run_teacher, device)
    for name, full_head in (("depth_only_head", False), ("full_head", True)):
        (depth, _), times[name], _ = timed(
            lambda: teacher.decode(features, height, width, head_chunk, full_head=full_head),
            device)
    del features
    student_features, times["student_encoder"], _ = timed(run_student, device)
    if not (torch.isfinite(depth).all()
            and all(torch.isfinite(f).all() for f in student_features)):
        raise SystemExit("FATAL: a model's output has NaN or infinite values")
    return times


def sweep(student, teacher, frames: torch.Tensor, args: argparse.Namespace) -> dict:
    """
    Time every view count. Large ones use fewer runs, like the RepViT branch.
    """
    results = {}
    for count in args.views:
        views = frames[:count].to(args.device)
        runs = args.runs if count <= 4 else min(args.runs, 3)
        warmup = args.warmup if count <= 2 else min(args.warmup, 1)
        for _ in range(warmup):
            time_scene(student, teacher, views, args.head_chunk)
        measured = [time_scene(student, teacher, views, args.head_chunk) for _ in range(runs)]
        row = {"runs": runs, "warmup": warmup}
        for name in PARTS:
            row[f"{name}_ms"] = statistics.median(m[name] for m in measured)
        da3, ours = row["teacher_encoder_ms"], row["student_encoder_ms"]
        row["teacher_full_ms"] = da3 + row["depth_only_head_ms"]
        row["student_full_ms"] = ours + row["depth_only_head_ms"]
        row["encoder_speedup"] = da3 / ours
        row["full_model_speedup"] = row["teacher_full_ms"] / row["student_full_ms"]
        row["full_model_speedup_full_head"] = ((da3 + row["full_head_ms"])
                                               / (ours + row["full_head_ms"]))
        results[str(count)] = row
        print(f"{count:2d} views: DA3 {row['teacher_full_ms']:.0f} ms, student "
              f"{row['student_full_ms']:.0f} ms per scene ({row['full_model_speedup']:.1f}x; "
              f"encoders {row['encoder_speedup']:.1f}x)", flush=True)
    return results


def write_csv(data: dict, path: Path) -> None:
    """
    Save one row per view count, with the same columns as RepViT's scaling CSV.

    RepViT's "full" times run DA3's whole forward pass, so the full columns
    here use the full head (depth and rays), not the depth-only head.
    """
    columns = ["model", "run", "cpu", "threads", "size", "mode", "batch", "repeats",
               "teacher_backbone_ms", "student_backbone_ms", "teacher_full_ms",
               "student_full_ms", "teacher_backbone_ms_per_img", "student_backbone_ms_per_img",
               "teacher_full_ms_per_img", "student_full_ms_per_img", "backbone_speedup",
               "full_speedup", "input"]
    size = "x".join(map(str, data["image_size"]))
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for count, row in data["by_views"].items():
            n = int(count)
            totals = [row["teacher_encoder_ms"], row["student_encoder_ms"],
                      row["teacher_encoder_ms"] + row["full_head_ms"],
                      row["student_encoder_ms"] + row["full_head_ms"]]
            writer.writerow([data["student"], Path(data["checkpoint"]).parent.name,
                             data["device"], data["threads"], size, "views", n, row["runs"],
                             *[round(t, 1) for t in totals], *[round(t / n, 1) for t in totals],
                             round(row["encoder_speedup"], 2),
                             round(row["full_model_speedup_full_head"], 2),
                             f"scene{data['scene']}"])
    print(f"saved {path}")


def plot(data: dict, path: Path) -> None:
    """
    Plot time per scene and speedup against the number of views.
    """
    # imported here so the timing doesn't need matplotlib until the end.
    from make_figures import DA3_COLOR, STUDENT_COLOR, MUTED, plt, save, use_log_axis

    counts = sorted(data["by_views"], key=int)
    views = [int(c) for c in counts]
    rows = [data["by_views"][c] for c in counts]
    longest = max(r["teacher_full_ms"] for r in rows)
    unit, divisor = ("s", 1000) if longest >= 1000 else ("ms", 1)

    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.6))
    for key, label, color in (("teacher_full_ms", "DA3", DA3_COLOR),
                              ("student_full_ms", "Student", STUDENT_COLOR)):
        values = [r[key] / divisor for r in rows]
        left.plot(views, values, color=color, marker="o", markersize=6, label=label)
        left.annotate(f"{label}  {values[-1]:.1f} {unit}", (views[-1], values[-1]),
                      xytext=(6, 0), textcoords="offset points", va="center", color=MUTED)
    use_log_axis(left.xaxis, views)
    left.set_yscale("log")
    left.set(title="Time per scene (encoder + depth-only head)", xlabel="Views per scene",
             ylabel=f"Time ({unit}, log scale)", xlim=(views[0] / 1.3, views[-1] * 2.6))
    left.grid(which="major")
    left.legend(loc="upper left")

    for key, label, style in (("full_model_speedup", "Encoder + depth-only head", "-"),
                              ("encoder_speedup", "Encoder only", "--")):
        values = [r[key] for r in rows]
        right.plot(views, values, color=STUDENT_COLOR, linestyle=style, marker="o",
                   markersize=6, label=label)
        for x, y in zip(views, values):
            right.annotate(f"{y:.1f}×", (x, y), xytext=(0, 7), textcoords="offset points",
                           ha="center", fontsize=8, color=MUTED)
    use_log_axis(right.xaxis, views)
    right.set(title="Student speedup over DA3", xlabel="Views per scene",
              ylabel="Speedup (×)", ylim=(0, 1.2 * max(r["encoder_speedup"] for r in rows)),
              xlim=(views[0] / 1.3, views[-1] * 1.3))
    right.grid(axis="y")
    right.legend(loc="upper left")

    precision = "bf16 encoders" if data["encoder_precision"] == "bf16" else "fp32"
    fig.suptitle(f"View-count sweep, scene {data['scene']}, "
                 f"{data['image_size'][0]}×{data['image_size'][1]}\n{data['device']} ({precision})")
    save(fig, path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, help="folder with the test scenes")
    parser.add_argument("--scene", type=int, default=400, help="scene whose first frames are used")
    parser.add_argument("--checkpoint", type=Path, help="best.pt saved by train.py")
    parser.add_argument("--out", type=Path, required=True, help="JSON file to save")
    parser.add_argument("--device", default="cpu", choices=["cuda", "cpu"])
    parser.add_argument("--views", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--runs", type=int, default=5, help="timed runs (3 above 4 views)")
    parser.add_argument("--warmup", type=int, default=2, help="warmup runs (1 above 2 views)")
    parser.add_argument("--head-chunk", type=int, default=4,
                        help="views sent through the depth head at a time")
    parser.add_argument("--threads", type=int, default=8, help="CPU threads (CPU only)")
    parser.add_argument("--pinhole", action="store_true",
                        help="use our undistorted pinhole images instead of raw fisheye crops")
    parser.add_argument("--plot-only", action="store_true",
                        help="redraw the figure from --out without timing anything")
    args = parser.parse_args()
    out = args.out.expanduser()
    figure = out.with_suffix(".png")
    if args.plot_only:
        plot(json.loads(out.read_text()), figure)
        return
    if args.root is None or args.checkpoint is None:
        parser.error("--root and --checkpoint are required unless --plot-only is used")
    if min(*args.views, args.runs, args.head_chunk, args.threads) < 1 or args.warmup < 0:
        parser.error("view counts, --runs, --head-chunk and --threads must be at least 1")
    args.views = sorted(set(args.views))

    # imported here so --plot-only doesn't need DA3 or the dataset code.
    from ase_dataset import ASEDataset
    from da3_teacher import DA3Teacher
    from fastvit_student import FastViTStudent, fuse_for_inference

    device = torch.device(args.device)
    if args.device == "cpu":
        torch.set_num_threads(args.threads)
        name = f"{cpu_name()}, {torch.get_num_threads()} threads"
    elif torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        name = torch.cuda.get_device_name()
    else:
        raise SystemExit("FATAL: --device cuda needs a GPU that supports bf16, such as an L40S.")
    print(f"device: {name}  torch: {torch.__version__}")

    checkpoint = torch.load(args.checkpoint.expanduser(), map_location="cpu", weights_only=True)
    settings = checkpoint["settings"]
    dataset = ASEDataset(args.root.expanduser(), split="all", size=settings["image_size"],
                         load_depth=False, max_frames_per_scene=max(args.views),
                         frame_selection="first", raw_fisheye=not args.pinhole)
    indices = [i for i, sample in enumerate(dataset.samples) if sample[0] == args.scene]
    if len(indices) < max(args.views):
        raise SystemExit(f"FATAL: scene {args.scene} has {len(indices)} frames, "
                         f"but {max(args.views)} are needed")
    items = [dataset[i] for i in indices]
    frames = torch.stack([item["image"] for item in items])
    print(f"loaded frames {[item['frame_id'] for item in items]} of scene {args.scene}: "
          f"{tuple(frames.shape)}", flush=True)

    teacher = DA3Teacher(settings["teacher"]).float().to(device)
    student = FastViTStudent(settings["student"], pretrained=False,
                             out_dim=2 * teacher.backbone.pretrained.embed_dim,
                             num_outputs=len(teacher.out_layers))
    student.load_state_dict(checkpoint["student"])
    student = fuse_for_inference(student.float().to(device))

    data = {
        "checkpoint": str(args.checkpoint), "step": checkpoint["step"],
        "teacher": settings["teacher"], "student": settings["student"],
        "device": name, "threads": args.threads if args.device == "cpu" else None,
        "torch": torch.__version__,
        "encoder_precision": "bf16" if args.device == "cuda" else "fp32",
        "head_precision": "fp32", "fused": True, "mode": "views",
        "image_size": list(frames.shape[-2:]), "head_chunk": args.head_chunk,
        "geometry": "pinhole" if args.pinhole else "raw_fisheye_center_crop",
        "scene": args.scene, "frames": [item["frame_id"] for item in items],
        "times": "ms per scene (all views), median of the runs",
    }
    data["by_views"] = sweep(student, teacher, frames, args)

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2))
    print(f"saved {out}")
    write_csv(data, out.with_name(out.stem + "_scaling.csv"))
    plot(data, figure)


if __name__ == "__main__":
    main()
