#!/usr/bin/env python3
"""Poster eval: monocular, 700x700, first N frames of each held-out ASE scene (400-409).

Every image is its own 1-view input (no cross-view context). Default inputs are the RAW ASE
frames as stored (704x704 fisheye, rotated as in the dataset) resized to 700x700 by DA3's own
preprocessing; GT is the raw ASE depth (distance along the ray, mm) resized to 700x700 with
nearest-neighbour, no rectification and no ray->Z conversion. (A rectified manifest from
rectify_ase.py also works unchanged.) DA3-GIANT runs at 700x700 (50x50 patches); the TinyViT
student gets the same 700x700 tensor and resizes it to 512x512 internally.
Depth is predicted at 700x700.

Output layout (--out, default results/poster-eval):
    frames.csv                     the benchmark definition: scene_id, frame, ASE member
    inputs/scene<id>_frame<NN>.png     the exact 700x700 RGB every model must use
    depth/gt/scene<id>_frame<NN>.png   GT depth (raw ASE: ray distance), uint16 millimetres, 0 = invalid
    depth/da3/scene<id>_frame<NN>.png  DA3-GIANT depth, median-scaled to GT, uint16 mm
    depth/<name>/...               this student, same format          <- compare_models.py input
    vis/<name>/<name>_scene<id>_frame<NN>.png   the 200 viewable images (blue colormap)
    vis/{gt,da3,<name>_err,da3_err}/...     matching GT / DA3 / error visualisations
    metrics/<name>_per_image.csv, metrics/<name>_summary.json, summary.md

The raw depth folders are what any other student (FastViT, RepViT, ...) exports in the same
format, so compare_models.py can score every model on identical pixels.

    python scripts/distillation/poster_eval.py \
        --checkpoint results/distill/tinyvit_pinhole/best.pt \
        --manifest data/distillation/ase_holdout400_pinhole/test.jsonl
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

import kd_utils as K
from ase_zip_dataset import ASEMultiViewDataset, collate_scenes
from depth_colors import colorize_depth, colorize_error, depth_range, median_scale
from student_models.da3_student import load_student_checkpoint

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def frame_number(member: str) -> int:
    m = re.search(r"(\d+)\.\w+$", member)
    return int(m.group(1)) if m else -1


def save_depth_mm(path: Path, depth_m: np.ndarray, valid: np.ndarray):
    """uint16 PNG in millimetres, 0 = invalid (lossless to 1 mm, up to 65.5 m)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    mm = np.where(valid & np.isfinite(depth_m), np.round(depth_m * 1000.0), 0)
    Image.fromarray(np.clip(mm, 0, 65535).astype(np.uint16)).save(path)


def save_png(path: Path, rgb: np.ndarray, label: str = ""):
    """Save an RGB image; optionally stamp `label` in the top-left corner (white on dark box)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(rgb)
    if label:
        from PIL import ImageDraw, ImageFont
        draw = ImageDraw.Draw(im)
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", 22)
        except OSError:
            font = ImageFont.load_default()
        x0, y0, x1, y1 = draw.textbbox((10, 8), label, font=font)
        draw.rectangle((x0 - 6, y0 - 4, x1 + 6, y1 + 4), fill=(7, 31, 66))
        draw.text((10, 8), label, fill=(255, 255, 255), font=font)
    im.save(path)


def metrics(pred, gt, valid):
    p, t = pred[valid], gt[valid]
    if p.size < 10:
        return {}
    ratio = np.maximum(p / t, t / p)
    return {"abs_rel": float(np.mean(np.abs(p - t) / t)),
            "rmse": float(np.sqrt(np.mean((p - t) ** 2))),
            "delta1": float(np.mean(ratio < 1.25))}


def timed(fn, cuda):
    if cuda:
        torch.cuda.synchronize()
    t = time.perf_counter()
    out = fn()
    if cuda:
        torch.cuda.synchronize()
    return out, time.perf_counter() - t


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--manifest", default="data/distillation/ase_holdout400_pinhole/test.jsonl")
    p.add_argument("--teacher", default="")
    p.add_argument("--frames", type=int, default=20, help="first N frames of every scene")
    p.add_argument("--res", type=int, default=700, help="model input size (multiple of 14)")
    p.add_argument("--out", default="results/poster-eval")
    p.add_argument("--name", default="tinyvit", help="model name used in folder and file names")
    p.add_argument("--full-head", action="store_true", help="keep the ray branch (default: depth-only)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--no-labeled", dest="labeled", action="store_false",
                   help="skip vis/<name>_labeled/ (copies with model/scene/frame stamped on)")
    a = p.parse_args()
    assert a.res % 14 == 0, "--res must be a multiple of 14"

    dev = torch.device(a.device)
    cuda = dev.type == "cuda"
    out = Path(a.out)

    student, ck = load_student_checkpoint(a.checkpoint)
    api = K.load_teacher(a.teacher or ck.get("teacher", "depth-anything/DA3-GIANT"), dev)
    net = api.model
    from depth_anything_3.model.da3 import DepthAnything3Net
    snet = DepthAnything3Net(net=student.to(dev).eval(), head=net.head, cam_dec=net.cam_dec,
                             cam_enc=net.cam_enc).to(dev).eval()
    if not a.full_head:
        K.make_head_depth_only(net.head)  # shared head; identical depth, no ray branch

    ds = ASEMultiViewDataset(a.manifest, num_views=1, process_res=a.res, mode="eval",
                             load_depth=True, frames_per_scene=a.frames, frame_pick="first")
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=2, collate_fn=collate_scenes)
    print(f"{len(ds)} images ({len(ds.rows)} scenes x first {a.frames} frames), input {a.res}x{a.res}, "
          f"monocular, student internal 512x512, {'full' if a.full_head else 'depth-only'} head")
    amp = dict(device_type=dev.type, dtype=K.amp_dtype(), enabled=cuda)

    rows, frames = [], []
    with torch.no_grad():
        for i, b in enumerate(loader):
            x = b["images"].to(dev)                              # [1, 1, 3, res, res]
            assert x.shape[-2:] == (a.res, a.res), f"input {tuple(x.shape)} is not {a.res}x{a.res}"

            def run(m):
                with torch.autocast(**amp):
                    return m(x, None, None, [], False, False, K.REF_VIEW_STRATEGY)

            t_out, t_sec = timed(lambda: run(net), cuda)
            s_out, s_sec = timed(lambda: run(snet), cuda)
            td = t_out.depth[0, 0].float().cpu().numpy()
            sd = s_out.depth[0, 0].float().cpu().numpy()
            gt = b["gt_depth"][0, 0].numpy().astype(np.float32)
            valid = np.isfinite(gt) & (gt > 0)
            ts, ss = median_scale(td, gt, valid), median_scale(sd, gt, valid)

            sid, member = b["scene_id"][0], b["members"][0][0]
            fno = frame_number(member)
            tag = f"scene{sid}_frame{fno:02d}"
            frames.append({"scene_id": sid, "frame": fno, "member": member, "file": f"{tag}.png"})

            # raw depth (for scoring) -- shared GT/DA3/inputs are rewritten identically each run
            rgb = ((b["images"][0, 0] * STD + MEAN).clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            save_png(out / "inputs" / f"{tag}.png", rgb)
            save_depth_mm(out / "depth" / "gt" / f"{tag}.png", gt, valid)
            save_depth_mm(out / "depth" / "da3" / f"{tag}.png", ts, np.ones_like(valid))
            save_depth_mm(out / "depth" / a.name / f"{tag}.png", ss, np.ones_like(valid))

            # visualisations (for looking at / the poster)
            lo, hi = depth_range(gt, valid)
            err = lambda d: np.abs(d - gt) / np.maximum(gt, 1e-6) * 100  # noqa: E731
            save_png(out / "vis" / a.name / f"{a.name}_{tag}.png", colorize_depth(ss, lo, hi, valid))
            if a.labeled:  # same 200 images with "tinyvit | scene 400 | frame 0" stamped on them
                save_png(out / "vis" / f"{a.name}_labeled" / f"{a.name}_{tag}.png",
                         colorize_depth(ss, lo, hi, valid), f"{a.name} | scene {sid} | frame {fno}")
            save_png(out / "vis" / f"{a.name}_err" / f"{a.name}_err_{tag}.png", colorize_error(err(ss), valid))
            save_png(out / "vis" / "da3" / f"da3_{tag}.png", colorize_depth(ts, lo, hi, valid))
            save_png(out / "vis" / "da3_err" / f"da3_err_{tag}.png", colorize_error(err(ts), valid))
            save_png(out / "vis" / "gt" / f"gt_{tag}.png", colorize_depth(gt, lo, hi, valid))

            m_t, m_s = metrics(ts, gt, valid), metrics(ss, gt, valid)
            m_st = metrics(ss, ts, valid & (ts > 0))
            rows.append({"scene_id": sid, "frame": fno, "file": f"{tag}.png",
                         "valid_frac": float(valid.mean()),
                         "teacher_ms": t_sec * 1000, "student_ms": s_sec * 1000,
                         **{f"teacher_vs_gt_{k}": v for k, v in m_t.items()},
                         **{f"student_vs_gt_{k}": v for k, v in m_s.items()},
                         **{f"student_vs_teacher_{k}": v for k, v in m_st.items()}})
            print(f"[{i + 1}/{len(ds)}] scene {sid} frame {fno}: AbsRel vs GT DA3 "
                  f"{m_t.get('abs_rel', float('nan')):.4f} / {a.name} {m_s.get('abs_rel', float('nan')):.4f}",
                  flush=True)

    with open(out / "frames.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(frames[0]))
        w.writeheader()
        w.writerows(frames)
    (out / "metrics").mkdir(parents=True, exist_ok=True)
    with open(out / "metrics" / f"{a.name}_per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def mean(k, rs=rows):
        v = [r[k] for r in rs if k in r and np.isfinite(r[k])]
        return float(np.mean(v)) if v else float("nan")

    timing = rows[1:] if len(rows) > 1 else rows  # first image includes warm-up
    agg = {k: mean(k) for k in rows[0] if k.endswith(("abs_rel", "rmse", "delta1"))}
    agg.update({"teacher_ms": mean("teacher_ms", timing), "student_ms": mean("student_ms", timing),
                "num_scenes": len({r["scene_id"] for r in rows}), "num_images": len(rows)})
    agg["gpu_speedup"] = agg["teacher_ms"] / max(agg["student_ms"], 1e-9)
    protocol = (f"monocular, first {a.frames} frames per scene, {a.res}x{a.res} input, "
                f"student internal 512x512, per-image median scaling, "
                f"{'full' if a.full_head else 'depth-only'} head")
    (out / "metrics" / f"{a.name}_summary.json").write_text(json.dumps(
        {"model": a.name, "checkpoint": a.checkpoint, "step": ck.get("step"), "manifest": a.manifest,
         "protocol": protocol, "device": torch.cuda.get_device_name(0) if cuda else "cpu",
         "git": K.git_info(), "metrics": agg}, indent=2))
    print(f"\n{protocol}\n{agg['num_images']} images / {agg['num_scenes']} scenes: AbsRel vs GT "
          f"DA3 {agg.get('teacher_vs_gt_abs_rel', float('nan')):.4f}, {a.name} "
          f"{agg.get('student_vs_gt_abs_rel', float('nan')):.4f}; GPU {agg['teacher_ms']:.1f} vs "
          f"{agg['student_ms']:.1f} ms/image ({agg['gpu_speedup']:.1f}x)")
    print(f"Wrote {out}. Next: python scripts/distillation/compare_models.py --root {out}")


if __name__ == "__main__":
    main()
