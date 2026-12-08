#!/usr/bin/env python3
"""
CPU latency of DA3-GIANT and a student: encoder + depth-only head, fp32, 8 threads, 700x700.

Two modes:
    --mode sweep     scene 400 from its first frame: N views = frames 0..N-1 as one input,
                     N = 1, 2, 4, 8, 16 (median of 5 runs, 3 above 4 views, after 2 warmups,
                     1 above 2 views)
    --mode testset   all 50 four-view groups of the test set (scenes 400-409, first 20
                     frames, groups 0-3, 4-7, ...), each timed once after one warmup

Both models get the same input. DA3's depth head is the same frozen module for
both, so it's timed once per input and added to each encoder's time. The ray
branch of the head is skipped (depth-only head). The student is fused
(reparameterize) first. Loading and rectifying images isn't timed.

    PYTHONPATH=. python -m evaluation.latency --mode sweep --data-root /path/to/ase_400_409 \\
        --ckpt /path/to/runs/fastvit/best.pt --name fastvit_sa24

Adds rows to a shared CSV (rows from an earlier run of the same model on the
same CPU and thread count are replaced):
    sweep:    results/latency_vs_views.csv        one row per model and view count
    testset:  results/latency_testset_4views.csv  one row per model
DA3-GIANT gets its own rows. --no-teacher skips timing DA3 (only if it's
already in the CSV for the same CPU model and thread count).
"""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

import torch

from evaluation.common import TestSet, cpu_name, load_models, parse_scenes, upsert_csv, view_groups

DEFAULT_CSV = {"sweep": "results/latency_vs_views.csv",
               "testset": "results/latency_testset_4views.csv"}


def timed(function, device: torch.device):
    """
    Run a function and return its result and time in ms.
    """
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    result = function()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return result, 1000 * (time.perf_counter() - start)


@torch.no_grad()
def time_input(net, student, x: torch.Tensor, device: torch.device, with_teacher: bool) -> dict:
    """
    Time each part once on one input x [1, N, 3, H, W]. Returns ms per part.
    """
    from train.teacher import features, head_depth

    amp = dict(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")
    height, width = x.shape[-2:]
    times, feats = {}, None
    with torch.autocast(**amp):
        if with_teacher:
            feats, times["teacher_encoder"] = timed(lambda: features(net, x), device)
        if student is not None:
            s_feats, times["student_encoder"] = timed(lambda: student(x)[0], device)
            feats = feats or s_feats
    # the head does the same work on either model's features.
    out, times["head"] = timed(lambda: head_depth(net, feats, height, width), device)
    if not torch.isfinite(out).all():
        raise SystemExit("FATAL: the depth output has NaN or infinite values")
    return times


def model_rows(times: dict, views: int, base: dict, student_name: str, teacher_name: str,
               info: dict) -> list[dict]:
    """
    One CSV row per timed model: encoder, head and end-to-end times, per pass and per image.
    """
    rows = []
    for who, name in (("teacher", teacher_name), ("student", student_name)):
        if f"{who}_encoder" not in times:
            continue
        encoder, head = times[f"{who}_encoder"], times["head"]
        params = info.get("params_m", {}) if who == "student" else {}
        rows.append({"model": name, **base, "views": views,
                     "encoder_ms": round(encoder, 1), "head_ms": round(head, 1),
                     "total_ms": round(encoder + head, 1),
                     "total_ms_per_image": round((encoder + head) / views, 1),
                     "encoder_share": round(encoder / (encoder + head), 3),
                     "params_total_m": params.get("total", ""),
                     "trunk": info.get("trunk", "") if who == "student" else "",
                     "checkpoint": info.get("checkpoint", "") if who == "student" else ""})
    if len(rows) == 2:
        rows[1]["speedup_vs_teacher"] = round(rows[0]["total_ms"] / rows[1]["total_ms"], 2)
        rows[1]["encoder_speedup_vs_teacher"] = round(times["teacher_encoder"]
                                                      / times["student_encoder"], 2)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", required=True, choices=["sweep", "testset"])
    parser.add_argument("--data-root", type=Path, required=True,
                        help="folder with the scene folders 400..409")
    parser.add_argument("--ckpt", type=Path, help="student checkpoint from train.py (best.pt)")
    parser.add_argument("--name", default="", help="student name in the CSV, such as fastvit_sa24")
    parser.add_argument("--csv", type=Path, help="shared CSV (default depends on --mode, see above)")
    parser.add_argument("--views", type=int, nargs="+", default=[1, 2, 4, 8, 16],
                        help="view counts for --mode sweep")
    parser.add_argument("--sweep-scene", type=int, default=400)
    parser.add_argument("--test-views", type=int, default=4, help="views per group for --mode testset")
    parser.add_argument("--scenes", type=parse_scenes, default="400-409")
    parser.add_argument("--frames-per-scene", type=int, default=20)
    parser.add_argument("--teacher", default="depth-anything/DA3-GIANT")
    parser.add_argument("--no-teacher", action="store_true", help="don't time DA3")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.ckpt is None and args.no_teacher:
        parser.error("nothing to time: give --ckpt, or leave out --no-teacher")
    if args.ckpt is not None and not args.name:
        parser.error("--name is required with --ckpt")

    from train.teacher import make_head_depth_only

    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(args.threads)
        hardware = cpu_name()
    else:
        hardware = torch.cuda.get_device_name()
    net, student, info = load_models(args.ckpt, args.teacher, device)
    make_head_depth_only(net.head)
    with_teacher = not args.no_teacher
    teacher_name = args.teacher.split("/")[-1]
    base = {"mode": args.mode, "hardware": hardware, "device": args.device,
            "threads": torch.get_num_threads() if device.type == "cpu" else "",
            "precision": "fp32" if device.type == "cpu" else "bf16 encoders, fp32 head",
            "torch": torch.__version__, "date": time.strftime("%Y-%m-%d")}
    print(f"{hardware} | {base['threads']} threads | torch {torch.__version__} | "
          f"student {args.name or '-'} {info}", flush=True)

    rows = []
    if args.mode == "sweep":
        views = sorted(set(args.views))
        test = TestSet(args.data_root, [args.sweep_scene], max(views))
        images, _ = test.scene_frames(args.sweep_scene)
        base["input"] = f"scene {args.sweep_scene}, frames 0..N-1"
        for n in views:
            x = images[:n][None].to(device)
            runs, warmup = (5 if n <= 4 else 3), (2 if n <= 2 else 1)
            for _ in range(warmup):
                time_input(net, student, x, device, with_teacher)
            measured = [time_input(net, student, x, device, with_teacher) for _ in range(runs)]
            times = {p: statistics.median(m[p] for m in measured) for p in measured[0]}
            new = model_rows(times, n, {**base, "runs": runs, "statistic": "median"},
                             args.name, teacher_name, info)
            rows += new
            print(f"{n:2d} views: " + "; ".join(f"{r['model']} {r['total_ms'] / 1000:.2f} s "
                                                f"({r['total_ms_per_image'] / 1000:.2f} s/image)"
                                                for r in new), flush=True)
        key = ("model", "mode", "hardware", "threads", "views")
    else:
        test = TestSet(args.data_root, args.scenes, args.frames_per_scene)
        measured = []
        for scene in args.scenes:
            images, _ = test.scene_frames(scene)
            for first, _ in view_groups(len(test.frames[scene]), args.test_views):
                x = images[first:first + args.test_views][None].to(device)
                if not measured:
                    time_input(net, student, x, device, with_teacher)    # one warmup
                measured.append(time_input(net, student, x, device, with_teacher))
                print(f"  group {len(measured)}: scene {scene}, frames {first}-"
                      f"{first + args.test_views - 1}: "
                      + ", ".join(f"{k} {v / 1000:.2f} s" for k, v in measured[-1].items()),
                      flush=True)
        times = {p: statistics.mean(m[p] for m in measured) for p in measured[0]}
        base["input"] = (f"scenes {args.scenes[0]}-{args.scenes[-1]}, first "
                         f"{args.frames_per_scene} frames, {len(measured)} groups")
        rows = model_rows(times, args.test_views, {**base, "runs": len(measured),
                                                   "statistic": "mean over groups"},
                          args.name, teacher_name, info)
        for r in rows:
            print(f"{r['model']}: {r['total_ms'] / 1000:.2f} s per {args.test_views}-view group, "
                  f"{r['total_ms_per_image'] / 1000:.2f} s per image")
        key = ("model", "mode", "hardware", "threads")

    upsert_csv(args.csv or Path(DEFAULT_CSV[args.mode]), rows, key)


if __name__ == "__main__":
    main()
