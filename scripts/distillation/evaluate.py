#!/usr/bin/env python3
"""Evaluate the distilled TinyViT-DA3 against DA3-GIANT on held-out ASE scenes.

For every test scene (deterministic multi-view window) it reports:
  * student vs teacher depth   (AbsRel, delta1, RMSE after one median scale per scene)
  * teacher vs ASE GT depth    } only with --gt-depth (ASE uint16 PNG / --depth-scale)
  * student vs ASE GT depth    }   both "scene-scale" and "per-view-scale" alignment
  * relative-rotation error of student poses vs teacher poses (deg)
  * GPU latency of both full pipelines
and writes per-scene CSV, summary JSON/Markdown, and side-by-side depth visualisations.

--export also writes a standalone CPU model (student backbone + DA3 head + cam_dec,
no 1.1B-param giant backbone) for predict_depth.py / benchmark_cpu.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import kd_utils as K
from ase_zip_dataset import ASEMultiViewDataset, collate_scenes
from student_models.da3_student import load_student_checkpoint

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


CMAP = "inferno"  # set from --cmap; "gray" = near white, far black


def colorize(depth: np.ndarray, lo: float, hi: float) -> np.ndarray:
    import cv2
    inv = 1.0 / np.clip(depth, 1e-6, None)
    x8 = (np.clip((inv - lo) / max(hi - lo, 1e-9), 0, 1) * 255).astype(np.uint8)
    if CMAP == "gray":
        return np.repeat(x8[..., None], 3, axis=-1)
    cmap = {"inferno": cv2.COLORMAP_INFERNO, "turbo": cv2.COLORMAP_TURBO,
            "magma": cv2.COLORMAP_MAGMA}[CMAP]
    return cv2.applyColorMap(x8, cmap)[..., ::-1]


def save_vis(path: Path, images, t_depth, s_depth, gt=None):
    """Rows = views; cols = RGB | DA3-GIANT | TinyViT student | [GT] | |log ratio| error."""
    import cv2
    rows = []
    s_scaled = s_depth * (np.median(t_depth) / np.median(s_depth))
    inv_t = 1.0 / np.clip(t_depth, 1e-6, None)
    lo, hi = np.percentile(inv_t, 2), np.percentile(inv_t, 98)
    for v in range(images.shape[0]):
        rgb = ((images[v] * STD + MEAN).clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        cols = [rgb, colorize(t_depth[v], lo, hi), colorize(s_scaled[v], lo, hi)]
        if gt is not None:
            g = gt[v].copy()
            valid = g > 0
            if valid.sum() > 10:
                g = g * (np.median(t_depth[v][valid]) / np.median(g[valid]))
            col = colorize(np.where(valid, g, 1e6), lo, hi)
            col[~valid] = 0
            cols.append(col)
        err = np.abs(np.log(np.clip(s_scaled[v], 1e-6, None)) - np.log(np.clip(t_depth[v], 1e-6, None)))
        cols.append(cv2.applyColorMap((np.clip(err / 0.3, 0, 1) * 255).astype(np.uint8),
                                      cv2.COLORMAP_MAGMA)[..., ::-1])
        rows.append(np.concatenate(cols, axis=1))
    grid = np.concatenate(rows, axis=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), grid[..., ::-1])

    # Individual images + raw depth arrays, e.g. scene_00036/view0_teacher.png
    names = ["rgb", "teacher", "student"] + (["gt"] if gt is not None else []) + ["error"]
    sub = path.with_suffix("")
    sub.mkdir(parents=True, exist_ok=True)
    w = images.shape[-1]
    for v, row in enumerate(rows):
        for j, name in enumerate(names):
            cv2.imwrite(str(sub / f"view{v}_{name}.png"), row[:, j * w:(j + 1) * w][..., ::-1])
    raw = {"teacher_depth": t_depth, "student_depth": s_depth, "student_depth_scaled": s_scaled}
    if gt is not None:
        raw["gt_depth_m"] = gt
    np.savez_compressed(sub / "depths.npz", **raw)


def export_standalone(student, net, ckpt, path: Path):
    torch.save({
        "student": student.state_dict(),
        "student_config": student.config,
        "encoder_factory": ckpt.get("encoder_factory", "student_models.tinyvit_encoder:build_tinyvit_encoder"),
        "teacher_model_name": ckpt.get("teacher_model_name", "da3-giant"),
        "process_res": ckpt.get("process_res", 504),
        "head": net.head.state_dict(),
        "cam_dec": net.cam_dec.state_dict() if net.cam_dec is not None else None,
        "cam_enc": net.cam_enc.state_dict() if net.cam_enc is not None else None,
    }, path)
    print(f"Exported standalone student model -> {path}")


def timed(fn, device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    out = fn()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return out, time.perf_counter() - t


def mean_of(rows, key):
    vals = [r[key] for r in rows if key in r and r[key] == r[key]]
    return float(np.mean(vals)) if vals else float("nan")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--manifest", default="data/distillation/ase_manifests/test.jsonl")
    p.add_argument("--teacher", default="")
    p.add_argument("--out", default="")
    p.add_argument("--views", type=int, nargs="+", default=[1, 4],
                   help="evaluate at each of these view counts (1 = monocular)")
    p.add_argument("--process-res", type=int, default=0, help="0 = use checkpoint's")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--gt-depth", action="store_true", help="also compare against ASE GT depth")
    p.add_argument("--depth-scale", type=float, default=1000.0, help="ASE PNG units per metre")
    p.add_argument("--gt-cos-map", default="",
                   help="cos(theta) map from ase_ray_to_z.py: converts ASE ray-distance GT to "
                        "Z-depth (what DA3 predicts). Without it GT stays ray distance.")
    p.add_argument("--vis", type=int, default=6, help="save visualisations for first N scenes")
    p.add_argument("--export", default="", help="write standalone CPU model to this path")
    p.add_argument("--device", default="cuda")
    p.add_argument("--cmap", default="inferno", choices=["inferno", "gray", "turbo", "magma"],
                   help="depth visualisation colours (gray = near white / far black)")
    p.add_argument("--save-preds-views", type=int, nargs="*", default=[1],
                   help="save RGB/GT/teacher/student depth (fp16 npz) for every scene at these view "
                        "counts; plot_results.py uses them for the percentile depth grid")
    p.add_argument("--frames-per-scene", type=int, default=0,
                   help="evaluate up to N evenly spaced frames per scene, each as its own sample "
                        "(use with --views 1 for per-image monocular eval); 0 = one window per scene")
    p.add_argument("--depth-only", action="store_true",
                   help="run both models with the depth-only head (skips the unused ray branch); "
                        "depth is identical, timings are faster; poses then come from cam_dec only")
    args = p.parse_args()
    global CMAP
    CMAP = args.cmap

    device = torch.device(args.device)
    student, ckpt = load_student_checkpoint(args.checkpoint)
    student = student.to(device).eval()
    teacher_id = args.teacher or ckpt.get("teacher", "depth-anything/DA3-GIANT")
    res = args.process_res or ckpt.get("process_res", 504)
    out_dir = Path(args.out or Path(args.checkpoint).parent / "eval")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"checkpoint={args.checkpoint} step={ckpt.get('step')} teacher={teacher_id} res={res}")

    api = K.load_teacher(teacher_id, device)
    net = api.model
    from depth_anything_3.model.da3 import DepthAnything3Net
    student_net = DepthAnything3Net(net=student, head=net.head, cam_dec=net.cam_dec,
                                    cam_enc=net.cam_enc).to(device).eval()
    params = {
        "teacher_backbone_M": K.count_params(net.backbone) / 1e6,
        "student_backbone_M": K.count_params(student) / 1e6,
        "shared_head_M": (K.count_params(net.head) +
                          (K.count_params(net.cam_dec) if net.cam_dec is not None else 0)) / 1e6,
    }
    print(params)
    if args.depth_only:
        K.make_head_depth_only(net.head)  # shared by teacher and student nets
        print("Using depth-only head (ray branch skipped) for both models")
    rectified = False
    try:
        first = json.loads(next(l for l in open(args.manifest) if l.strip()))
        rectified = bool(first.get("depth_is_z"))
    except (StopIteration, OSError):
        pass
    if rectified:
        gt_type = "z (rectified pinhole)"
    elif args.gt_cos_map:
        gt_type = "z (ray*cos, fisheye)"
    else:
        gt_type = "ray distance (fisheye)"
    if args.export:
        export_standalone(student, net, ckpt, Path(args.export))

    amp = dict(device_type=device.type, dtype=K.amp_dtype(), enabled=device.type == "cuda")
    summary = {"checkpoint": str(args.checkpoint), "step": ckpt.get("step"), "params": params,
               "git_train": ckpt.get("git", "unrecorded"), "git_eval": K.git_info(),
               "manifest": args.manifest,
               "process_res": res, "gt_depth_type": gt_type, "rectified": rectified,
               "depth_only_head": args.depth_only, "by_views": {}}

    for V in args.views:
        ds = ASEMultiViewDataset(args.manifest, num_views=V, process_res=res, mode="eval",
                                 load_depth=args.gt_depth, depth_scale=args.depth_scale,
                                 cos_map=args.gt_cos_map or None,
                                 frames_per_scene=args.frames_per_scene)
        loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=2, collate_fn=collate_scenes)
        rows, view_rows = [], []
        with torch.no_grad():
            for i, batch in enumerate(loader):
                if args.limit and i >= args.limit:
                    break
                images = batch["images"].to(device)
                fidx = batch["frame_index"][0]
                tag = f"scene_{batch['scene_id'][0]:05d}" + (f"_f{fidx:03d}" if fidx >= 0 else "")

                def run(m):
                    with torch.autocast(**amp):
                        return m(images, None, None, [], False, False, K.REF_VIEW_STRATEGY)

                t_out, t_sec = timed(lambda: run(net), device)
                s_out, s_sec = timed(lambda: run(student_net), device)
                td, sd = t_out.depth[0].float(), s_out.depth[0].float()
                r = {"scene_id": batch["scene_id"][0], "views": V, "frame_index": fidx,
                     "teacher_sec": t_sec, "student_sec": s_sec}
                r.update({f"s_vs_t_{k}": v for k, v in K.depth_metrics(sd, td).items()})
                if V > 1 and "extrinsics" in t_out and "extrinsics" in s_out:
                    r["s_vs_t_rot_err_deg"] = K.rotation_error_deg(s_out.extrinsics[0], t_out.extrinsics[0])
                if args.gt_depth:
                    gt = batch["gt_depth"][0].to(device)
                    for name, d in (("teacher", td), ("student", sd)):
                        r.update({f"{name}_vs_gt_{k}": v for k, v in K.depth_metrics(d, gt).items()})
                        r.update({f"{name}_vs_gt_pv_{k}": v
                                  for k, v in K.depth_metrics(d, gt, per_view=True).items()})
                        if "gt_depth_ray" in batch:  # unconverted, to show the effect
                            gr = batch["gt_depth_ray"][0].to(device)
                            r.update({f"{name}_vs_gtray_{k}": v
                                      for k, v in K.depth_metrics(d, gr).items()})
                rows.append(r)

                # Per-image metrics (each view scaled on its own), for percentile plots.
                gt_s = batch["gt_depth"][0].to(device) if args.gt_depth else None
                for v in range(td.shape[0]):
                    vr = {"scene_id": batch["scene_id"][0], "views": V, "view": v,
                          "member": batch["members"][0][v], "pred_file": f"{tag}.npz"}
                    vr.update({f"s_vs_t_{k}": x for k, x in K.depth_metrics(sd[v:v + 1], td[v:v + 1]).items()})
                    if gt_s is not None:
                        for name, d in (("teacher", td), ("student", sd)):
                            vr.update({f"{name}_vs_gt_{k}": x for k, x in
                                       K.depth_metrics(d[v:v + 1], gt_s[v:v + 1]).items()})
                    view_rows.append(vr)

                if V in (args.save_preds_views or []):
                    img = (batch["images"][0] * STD + MEAN).clamp(0, 1)
                    pred = {"rgb": (img.permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8),
                            "teacher": td.cpu().numpy().astype(np.float16),
                            "student": sd.cpu().numpy().astype(np.float16),
                            "members": np.array(batch["members"][0])}
                    if gt_s is not None:
                        pred["gt"] = gt_s.cpu().numpy().astype(np.float16)
                    pdir = out_dir / f"preds_v{V}"
                    pdir.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(pdir / f"{tag}.npz", **pred)
                print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()),
                      flush=True)
                if i < args.vis:
                    save_vis(out_dir / f"vis_v{V}" / f"{tag}.png",
                             batch["images"][0], td.cpu().numpy(), sd.cpu().numpy(),
                             batch["gt_depth"][0].numpy() if args.gt_depth else None)

        keys = [k for k in rows[0] if k not in ("scene_id", "views", "frame_index")] if rows else []
        with open(out_dir / f"per_scene_v{V}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}))
            w.writeheader()
            w.writerows(rows)
        with open(out_dir / f"per_view_v{V}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=sorted({k for r in view_rows for k in r}))
            w.writeheader()
            w.writerows(view_rows)
        # drop the first scene from timing (warm-up / cudnn autotune)
        timing_rows = rows[1:] if len(rows) > 1 else rows
        agg = {k: mean_of(rows, k) for k in keys}
        agg["teacher_sec"] = mean_of(timing_rows, "teacher_sec")
        agg["student_sec"] = mean_of(timing_rows, "student_sec")
        agg["gpu_speedup"] = agg["teacher_sec"] / max(agg["student_sec"], 1e-9)
        agg["num_scenes"] = len({r["scene_id"] for r in rows})
        agg["num_images"] = len(view_rows)
        summary["by_views"][str(V)] = agg

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    lines = ["# TinyViT-DA3 vs DA3-GIANT", "",
             f"checkpoint `{args.checkpoint}` (step {ckpt.get('step')}), res {res}, "
             f"GT depth = {summary['gt_depth_type']}", "",
             f"Backbone params: teacher {params['teacher_backbone_M']:.1f}M, "
             f"student {params['student_backbone_M']:.1f}M; shared head {params['shared_head_M']:.1f}M", "",
             "| views | metric | value |", "|---|---|---|"]
    for V, agg in summary["by_views"].items():
        for k, v in agg.items():
            lines.append(f"| {V} | {k} | {v:.4f} |" if isinstance(v, float) else f"| {V} | {k} | {v} |")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nWrote {out_dir}")


if __name__ == "__main__":
    main()
