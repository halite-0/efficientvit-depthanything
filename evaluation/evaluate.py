#!/usr/bin/env python3
"""
Accuracy on the shared test set: ASE scenes 400-409, first 20 frames each (200 images), 4 views.

Each scene's 20 frames go through the model as five groups of 4 consecutive
frames (0-3, 4-7, ...), each one multi-view input [1, 4, 3, 700, 700], as in
training. DA3-GIANT gets the same groups. Every image is scored once.

Three comparisons per image, each after per-image median scaling:
    student_vs_gt        student depth vs ground-truth z-depth (meters)
    teacher_vs_gt        DA3-GIANT depth vs ground-truth z-depth (meters)
    student_vs_teacher   student depth vs DA3-GIANT depth, inside the fisheye image
AbsRel, RMSE and delta1 are averaged over the 200 images, with a 95% interval
from resampling scenes. Without --ckpt, only DA3-GIANT is evaluated.

    PYTHONPATH=. python -m evaluation.evaluate --data-root /path/to/ase_400_409 \\
        --ckpt /path/to/runs/fastvit/best.pt --name fastvit_sa24

Adds one row per comparison to the shared results/accuracy_4views.csv (rows
from an earlier run of the same model are replaced), and saves summary.json and
per_image.csv in results/eval/<name>/. A GPU is used for speed; CPU timing is
evaluation/latency.py.

With --save-depth DIR, also saves each scene's depth maps as DIR/<scene>.npz:
    frames                 the 20 vignette IDs
    gt                     ground-truth z-depth in meters, 0 = invalid  [20, 700, 700] float16
    teacher, student       raw predictions (student only with --ckpt)   [20, 700, 700] float16
    <comparison>_scale     per-image median scale factors, such as student_vs_gt_scale [20]
In meters: student * student_vs_gt_scale[:, None, None]. Outside the fisheye
image (gt == 0 at the corners) the predictions are not scored. It also saves
DIR/previews/teacher/<scene>_<frame>.png (700x700 blue-colormap depth maps) for
picking report figures. The student's maps always go to results/eval/<name>/depthmaps/
(small enough for git). DIR contains ASE data, so keep it out of git.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from evaluation.common import (COMPARISONS, FRAMES_PER_SCENE, METRICS, TestSet, depth_metrics,
                               load_models, parse_scenes, summarize, upsert_csv, view_groups)


# The team's depth colormap (as in distill/render_depth.py): near = light blue, far = dark navy.
DEPTH_COLORS = np.array([[0xf3, 0xf9, 0xff], [0x9d, 0xc8, 0xf7], [0x33, 0x8c, 0xed],
                         [0x17, 0x57, 0xac], [0x07, 0x1f, 0x42]], dtype=np.float64)
INVALID_RGB = (0x9c, 0x9c, 0x9c)


def colorize(d: torch.Tensor, lo: float, hi: float, valid: torch.Tensor) -> np.ndarray:
    """
    Depth in meters -> uint8 RGB [H, W, 3] on a fixed lo..hi range; invalid pixels are gray.
    """
    t = ((d - lo) / (hi - lo)).clamp(0, 1).numpy().astype(np.float64)
    pos = t * (len(DEPTH_COLORS) - 1)
    i = np.minimum(pos.astype(int), len(DEPTH_COLORS) - 2)
    frac = (pos - i)[..., None]
    rgb = DEPTH_COLORS[i] * (1 - frac) + DEPTH_COLORS[i + 1] * frac
    rgb = rgb.round().astype(np.uint8)
    rgb[~valid.numpy()] = INVALID_RGB
    return rgb


def save_previews(folders: dict, scene: int, frames: list, gt: torch.Tensor,
                  maps: dict, scales: dict, inside: torch.Tensor) -> None:
    """
    One 700x700 PNG per frame, <scene>_<frame>.png, in folders["student"] and/or folders["teacher"].

    Each prediction is median-scaled to the ground truth and uses its color range
    (2nd-98th percentile of the frame's valid depth), so the teacher's and every
    student's PNGs of a frame share one scale. Ground truth is in the .npz files.
    """
    from PIL import Image
    for name, folder in folders.items():
        if name in maps:
            folder.mkdir(parents=True, exist_ok=True)
    for i, frame in enumerate(frames):
        g = gt[i]
        valid = g > 0
        if int(valid.sum()) < 100:
            continue
        lo, hi = torch.quantile(g[valid].float(), torch.tensor([0.02, 0.98])).tolist()
        for name, folder in folders.items():
            scale = scales[f"{name}_vs_gt"][i].item()
            if name in maps and np.isfinite(scale):
                Image.fromarray(colorize(maps[name][i] * scale, lo, hi, inside)).save(
                    folder / f"{scene}_{frame}.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True,
                        help="folder with the scene folders 400..409 (rgb/ and depth/)")
    parser.add_argument("--ckpt", type=Path, help="student checkpoint from train.py (best.pt)")
    parser.add_argument("--name", required=True, help="model name in the results, such as fastvit_sa24")
    parser.add_argument("--csv", type=Path, default=Path("results/accuracy_4views.csv"),
                        help="shared CSV that every model's rows are added to")
    parser.add_argument("--out", type=Path, help="folder for the details (default results/eval/<name>)")
    parser.add_argument("--save-depth", type=Path,
                        help="folder for the depth maps, one <scene>.npz per scene (not for git: "
                             "about 0.5 GB per model, and gt is ASE data)")
    parser.add_argument("--views", type=int, default=4, help="views per input (team setting: 4)")
    parser.add_argument("--scenes", type=parse_scenes, default="400-409")
    parser.add_argument("--frames-per-scene", type=int, default=FRAMES_PER_SCENE)
    parser.add_argument("--teacher", default="depth-anything/DA3-GIANT")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("FATAL: no GPU found (--device cpu works but is very slow)")

    from train.teacher import Fp32Backbone, depth

    device = torch.device(args.device)
    amp = dict(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")
    test = TestSet(args.data_root, args.scenes, args.frames_per_scene)
    net, student, info = load_models(args.ckpt, args.teacher, device)
    backbone = Fp32Backbone(student) if student is not None else None
    print(f"{len(test)} test images from scenes {args.scenes}, {args.views} views per input; "
          f"model {args.name} {info}", flush=True)

    if args.save_depth:
        args.save_depth = args.save_depth.expanduser()
        args.save_depth.mkdir(parents=True, exist_ok=True)

    out = (args.out or Path("results/eval") / args.name).expanduser()
    folders = {"student": out / "depthmaps"}          # next to this model's per_image.csv, for git
    if args.save_depth:
        folders["teacher"] = args.save_depth / "previews" / "teacher"

    rows, start = [], time.time()
    for scene in args.scenes:
        images, gt = test.scene_frames(scene)
        frames = test.frames[scene]
        maps = {"teacher": torch.zeros_like(gt), "student": torch.zeros_like(gt)}
        scales = {c: torch.full((len(frames),), float("nan")) for c in COMPARISONS}
        for first, scored in view_groups(len(frames), args.views):
            x = images[first:first + args.views][None].to(device)
            with torch.no_grad(), torch.autocast(**amp):
                d_teacher = depth(net, x)[0].float().cpu()
                d_student = depth(net, x, backbone)[0].float().cpu() if backbone else None
            for v, keep in enumerate(scored):
                if not keep:
                    continue
                i, g = first + v, gt[first + v]
                maps["teacher"][i] = d_teacher[v]
                results = {"teacher_vs_gt": depth_metrics(d_teacher[v], g, g > 0)}
                if d_student is not None:
                    maps["student"][i] = d_student[v]
                    results["student_vs_gt"] = depth_metrics(d_student[v], g, g > 0)
                    results["student_vs_teacher"] = depth_metrics(d_student[v], d_teacher[v],
                                                                  test.inside)
                row = {"model": args.name, "views": args.views, "scene": scene,
                       "frame": frames[i], "group_first_frame": frames[first]}
                for comparison in COMPARISONS:
                    value = results.get(comparison)
                    if value is not None:
                        scales[comparison][i] = value["scale"]
                    for m in METRICS:
                        row[f"{comparison}_{m}"] = None if value is None else value[m]
                rows.append(row)
        if not backbone:
            del maps["student"]
        if args.save_depth:
            # raw (unscaled) predictions; multiply by the *_scale arrays to get meters
            np.savez_compressed(args.save_depth / f"{scene}.npz", frames=np.array(frames),
                                gt=gt.half().numpy(),
                                **{k: v.half().numpy() for k, v in maps.items()},
                                **{f"{c}_scale": s.numpy() for c, s in scales.items()})
        save_previews(folders, scene, frames, gt, maps, scales, test.inside)
        print(f"  scene {scene} done ({time.time() - start:.0f}s)", flush=True)

    summary = {"model": args.name, **info, "teacher": args.teacher, "views": args.views,
               "test_set": {"scenes": args.scenes, "frames_per_scene": args.frames_per_scene,
                            "frames": {str(s): f for s, f in test.frames.items()},
                            "geometry": f"pinhole {test.size}x{test.size}, focal "
                                        f"{test.camera.focal:.1f} px, upright (train/data.py)",
                            "ground_truth": "z-depth in meters; 0, 65535 and outside the fisheye "
                                            "image are invalid"},
               "metrics": "per-image median scaling, then mean over images; ci95 = 2.5th-97.5th "
                          "percentile over 1000 scene resamples",
               "precision": "bf16 encoders, fp32 head" if amp["enabled"] else "fp32",
               "results": {}}
    table = []
    print(f"\n{'comparison':<20}{'AbsRel':>8}{'RMSE':>8}{'delta1':>8}   ({args.views} views)")
    for comparison in COMPARISONS:
        s = summarize(rows, comparison)
        if s is None:
            continue
        summary["results"][comparison] = s
        params = info.get("params_m", {})
        table.append({"model": args.name, "comparison": comparison, "views": args.views,
                      **{m: round(s[m], 4) for m in METRICS},
                      **{f"{m}_ci95_{end}": round(s[f"{m}_ci95"][i], 4) for m in METRICS
                         for i, end in enumerate(("low", "high"))},
                      "n_images": s["n_images"], "trunk": info.get("trunk", ""),
                      "trunk_res": info.get("trunk_res", ""),
                      "params_trunk_m": params.get("trunk", ""),
                      "params_adapter_m": params.get("adapter", ""),
                      "params_total_m": params.get("total", ""),
                      "checkpoint": info.get("checkpoint", ""), "step": info.get("step", ""),
                      "date": time.strftime("%Y-%m-%d")})
        print(f"{comparison:<20}{s['absrel']:8.4f}{s['rmse']:8.4f}{s['delta1']:8.4f}")

    # DA3's rows are the same for every student, so they're stored once under its own name.
    for row in table:
        if row["comparison"] == "teacher_vs_gt":
            row.update(model=args.teacher.split("/")[-1], trunk="", trunk_res="",
                       params_trunk_m="", params_adapter_m="", params_total_m="",
                       checkpoint="", step="")
    upsert_csv(args.csv, table, key=("model", "comparison", "views"))

    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    with open(out / "per_image.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved summary.json and per_image.csv in {out}")


if __name__ == "__main__":
    main()
