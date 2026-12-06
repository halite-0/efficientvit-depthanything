#!/usr/bin/env python3
"""One-time ASE preprocessing: fisheye -> upright pinhole, ray distance -> Z-depth.

DA3 assumes a pinhole camera (P = R(D K^-1 p) + t), but ASE frames are Aria fisheye
images stored rotated 90 degrees. For every RGB/depth frame of every scene in the
manifests, this script:
  1. resamples RGB (bilinear) and depth (nearest) onto a virtual pinhole camera
     with projectaria_tools' official ASE RGB calibration,
  2. converts depth from distance-along-ray to pinhole Z-depth:
         z = r / ||K^-1 [u, v, 1]||
  3. rotates both 90 degrees clockwise so the scene is upright (same as SLAM3R's
     ASE preprocessing),
  4. writes one ZIP per scene with the SAME member names as the original
     ({id}/rgb/vignette*.jpg, {id}/depth/depth*.png: uint16 mm, 0 = invalid),
  5. writes new manifests (archive -> new ZIP, "depth_is_z": true), so distill.py /
     evaluate.py run unchanged with MANIFESTS=<out-manifests>.

Needs projectaria-tools (install it in a separate env so it can't upgrade da3's packages):
    python scripts/distillation/rectify_ase.py \
        --manifests data/distillation/ase_manifests \
        --out-root /orcd/scratch/orcd/013/radiaw/da3/datasets/ASE/pinhole_upright \
        --out-manifests data/distillation/ase_manifests_pinhole --workers 16
"""
from __future__ import annotations

import argparse
import io
import json
import os
import zipfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

_CTX = {}


def _init(size: int, focal: float):
    from projectaria_tools.core import calibration
    from projectaria_tools.projects import ase

    src = ase.get_ase_rgb_calibration()
    f = focal if focal > 0 else float(src.get_focal_lengths()[0])
    dst = calibration.get_linear_camera_calibration(
        size, size, f, "camera-rgb", src.get_transform_device_camera())
    fx, fy = (float(x) for x in dst.get_focal_lengths())
    cx, cy = (float(x) for x in dst.get_principal_point())
    v, u = np.indices((size, size), dtype=np.float64)
    norm = np.sqrt(((u - cx) / fx) ** 2 + ((v - cy) / fy) ** 2 + 1.0)  # ||K^-1 [u,v,1]||
    _CTX.update(calibration=calibration, src=src, dst=dst, norm=norm.astype(np.float32),
                K=[[fx, 0, cx], [0, fy, cy], [0, 0, 1]], src_size=tuple(int(x) for x in src.get_image_size()))


def rgb_to_depth_member(member: str) -> str:
    return member.replace("/rgb/vignette", "/depth/depth").rsplit(".", 1)[0] + ".png"


def list_rgb(zf: zipfile.ZipFile, scene_id: int):
    prefix = f"{scene_id}/rgb/"
    return sorted((n for n in zf.namelist()
                   if n.startswith(prefix) and n.lower().endswith((".jpg", ".jpeg", ".png"))),
                  key=lambda s: Path(s).name)


def process_scene(task):
    row, out_root, frame_step, overwrite = task
    from projectaria_tools.core.image import InterpolationMethod
    cal, src, dst, norm = _CTX["calibration"], _CTX["src"], _CTX["dst"], _CTX["norm"]
    # Nearest for depth so we never average across object boundaries.
    nearest = getattr(InterpolationMethod, "NEAREST_NEIGHBOR",
                      getattr(InterpolationMethod, "NEAREST", InterpolationMethod.BILINEAR))
    sid = int(row["scene_id"])
    out_zip = Path(out_root) / f"scene_{sid:05d}.zip"
    if out_zip.exists() and not overwrite:
        with zipfile.ZipFile(out_zip) as z:
            done = list_rgb(z, sid)
        return sid, str(out_zip), done, "skipped (exists)"

    with zipfile.ZipFile(row["archive"]) as zin:
        members = list_rgb(zin, sid)[::frame_step]
        keep = set(members) | set(row.get("frames", []))
        members = sorted(keep & set(list_rgb(zin, sid)), key=lambda s: Path(s).name)
        tmp = out_zip.with_suffix(".zip.tmp")
        n_depth = 0
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as zout:
            for m in members:
                rgb = np.array(Image.open(io.BytesIO(zin.read(m))).convert("RGB"))
                if rgb.shape[1::-1] != _CTX["src_size"]:
                    raise ValueError(f"{m}: size {rgb.shape} != calibration {_CTX['src_size']}")
                rect = cal.distort_by_calibration(rgb, dst, src, InterpolationMethod.BILINEAR)
                rect = np.ascontiguousarray(np.rot90(rect, k=3))
                buf = io.BytesIO()
                Image.fromarray(rect).save(buf, format="JPEG", quality=95)
                zout.writestr(m, buf.getvalue())

                dm = rgb_to_depth_member(m)
                try:
                    raw = np.array(Image.open(io.BytesIO(zin.read(dm))))
                except KeyError:
                    continue
                d = raw.astype(np.float32)
                d[(raw == 0) | (raw == 65535)] = 0.0                       # invalid
                d = cal.distort_by_calibration(d, dst, src, nearest)
                z = d / norm                                               # ray mm -> Z mm
                z = np.rot90(z, k=3)
                z = np.clip(np.round(z), 0, 65534).astype(np.uint16)
                buf = io.BytesIO()
                Image.fromarray(np.ascontiguousarray(z)).save(buf, format="PNG")
                zout.writestr(dm, buf.getvalue())
                n_depth += 1
        os.replace(tmp, out_zip)
    return sid, str(out_zip), members, f"{len(members)} rgb, {n_depth} depth"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifests", default="data/distillation/ase_manifests")
    p.add_argument("--out-root", required=True, help="where the per-scene ZIPs go (use scratch)")
    p.add_argument("--out-manifests", default="data/distillation/ase_manifests_pinhole")
    p.add_argument("--size", type=int, default=512, help="pinhole image size (square)")
    p.add_argument("--focal", type=float, default=0.0, help="pinhole focal px; 0 = fisheye's focal")
    p.add_argument("--frame-step", type=int, default=1, help="keep every Nth frame (saves time/disk)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    p.add_argument("--limit", type=int, default=0, help="scenes per split (0 = all), for a quick test")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    Path(args.out_root).mkdir(parents=True, exist_ok=True)
    out_man = Path(args.out_manifests)
    out_man.mkdir(parents=True, exist_ok=True)

    _init(args.size, args.focal)
    meta = {"size": args.size, "K_before_rotation": _CTX["K"], "rotation": "90deg clockwise (np.rot90 k=3)",
            "depth": "pinhole Z-depth, uint16 mm, 0 = invalid", "frame_step": args.frame_step}
    print("pinhole:", json.dumps(meta))
    (out_man / "rectification.json").write_text(json.dumps(meta, indent=2) + "\n")

    for split in args.splits:
        src = Path(args.manifests) / f"{split}.jsonl"
        rows = [json.loads(l) for l in src.read_text().splitlines() if l.strip()]
        if args.limit:
            rows = rows[:args.limit]
        tasks = [(r, args.out_root, args.frame_step, args.overwrite) for r in rows]
        results = {}
        with Pool(args.workers, initializer=_init, initargs=(args.size, args.focal)) as pool:
            for i, (sid, zpath, members, msg) in enumerate(pool.imap_unordered(process_scene, tasks), 1):
                results[sid] = (zpath, members)
                print(f"[{split} {i}/{len(tasks)}] scene {sid}: {msg}", flush=True)
        with (out_man / f"{split}.jsonl").open("w") as f:
            for r in rows:
                zpath, members = results[int(r["scene_id"])]
                frames = [m for m in r.get("frames", []) if m in set(members)] or members[:8]
                f.write(json.dumps({**r, "archive": zpath, "frames": frames, "all_frames": members,
                                    "num_rgb_available": len(members), "depth_is_z": True,
                                    "rectified": True}) + "\n")
        print(f"wrote {out_man / f'{split}.jsonl'} ({len(rows)} scenes)")


if __name__ == "__main__":
    main()
