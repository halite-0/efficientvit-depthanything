#!/usr/bin/env python3
"""Profile Depth Anything 3 on DTU scenes with torch.profiler.

DTU layout (as produced by DA3-BENCH's dtu.zip):
    <root>/Rectified/<scene>/*.png     49 views, 1600x1200
    <root>/Cameras/*_cam.txt

Each scene is run as a single DA3 forward over all 49 views at
``--process-res 840`` with ``upper_bound_resize``, which yields exactly
840x630 for the 4:3 DTU frames (840 = 60*14, 630 = 45*14).

The first scene is a warm-up: it absorbs CUDA context creation, cuDNN
autotune and allocator growth, and is excluded from the statistics. The
remaining scenes are recorded by torch.profiler with no warmup, so every
recorded step is real work.

Run from anywhere; set PYTHONPATH to the DA3 ``src`` directory.
"""

from __future__ import annotations

import argparse
import atexit
import glob
import json
import os
import statistics
import sys
import time

import torch


class _Tee:
    """Duplicate stdout/stderr into a log file without losing console output."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
        return len(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def isatty(self):
        return False

    def fileno(self):
        return self.streams[0].fileno()


def find_scenes(root: str) -> list[str]:
    rect = os.path.join(root, "Rectified")
    if not os.path.isdir(rect):
        raise SystemExit(f"FATAL: {rect} not found (expected <root>/Rectified/<scene>/*.png)")
    return sorted(d for d in os.listdir(rect) if os.path.isdir(os.path.join(rect, d)))


def scene_images(root: str, scene: str, max_views: int) -> list[str]:
    files = sorted(glob.glob(os.path.join(root, "Rectified", scene, "*.png")))
    if max_views:
        files = files[:max_views]
    if not files:
        raise SystemExit(f"FATAL: no PNGs in {root}/Rectified/{scene}")
    return files


def sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="DTU root containing Rectified/ and Cameras/")
    ap.add_argument("--model", default="depth-anything/DA3-LARGE",
                    help="HF repo id or local dir")
    ap.add_argument("--process-res", type=int, default=840,
                    help="longest side after resize (840 -> 840x630 on 4:3)")
    ap.add_argument("--process-res-method", default="upper_bound_resize",
                    choices=["upper_bound_resize", "lower_bound_resize",
                             "upper_bound_crop", "lower_bound_crop"])
    ap.add_argument("--scenes", type=int, default=5, help="how many scenes to touch")
    ap.add_argument("--warmup", type=int, default=1, help="leading scenes excluded from stats")
    ap.add_argument("--max-views", type=int, default=0, help="per scene (0 = all 49)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--trace", default="dtu_da3_trace.json")
    ap.add_argument("--out-json", default="dtu_da3_profile.json")
    ap.add_argument("--log", default="",
                    help="log file (default: <out-json dir>/dtu_profile.log)")
    ap.add_argument("--stacks", action="store_true", help="record python stacks (bigger trace)")
    args = ap.parse_args()

    log_path = args.log or os.path.join(
        os.path.dirname(os.path.abspath(args.out_json)) or ".", "dtu_profile.log")
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    _log = open(log_path, "w", buffering=1, encoding="utf-8")

    def _restore_streams():
        sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
        try:
            _log.flush()
            _log.close()
        except Exception:
            pass

    atexit.register(_restore_streams)
    sys.stdout = _Tee(sys.__stdout__, _log)
    sys.stderr = _Tee(sys.__stderr__, _log)

    if args.device.startswith("cuda"):
        props = torch.cuda.get_device_properties(0)
        print(f"gpu        : {props.name} ({props.total_memory / 2**30:.0f} GiB)", flush=True)

    scenes = find_scenes(args.root)
    if not scenes:
        raise SystemExit(f"FATAL: no scenes under {args.root}/Rectified")
    use = scenes[: args.scenes]
    if len(use) <= args.warmup:
        raise SystemExit(f"FATAL: --scenes {args.scenes} with --warmup {args.warmup} leaves nothing to profile")

    print(f"scenes     : {len(scenes)} total, using {len(use)}: {use}", flush=True)
    print(f"warmup     : first {args.warmup} scene(s), excluded from stats", flush=True)
    print(f"process_res: {args.process_res} ({args.process_res_method})", flush=True)
    print(f"views/scene: {args.max_views or 'all'}", flush=True)

    from depth_anything_3.api import DepthAnything3

    t_load = time.perf_counter()
    model = DepthAnything3.from_pretrained(args.model).to(args.device).eval()
    sync(args.device)
    print(f"model load : {time.perf_counter() - t_load:.1f}s", flush=True)

    def run_scene(scene: str) -> tuple[float, int, int]:
        paths = scene_images(args.root, scene, args.max_views)
        sync(args.device)
        t0 = time.perf_counter()
        try:
            pred = model.inference(
                paths,
                process_res=args.process_res,
                process_res_method=args.process_res_method,
            )
        except torch.cuda.OutOfMemoryError as exc:
            raise SystemExit(
                f"FATAL: CUDA OOM with {len(paths)} views at process_res="
                f"{args.process_res}. Retry with --max-views 24 (or 12).\n{exc}"
            )
        sync(args.device)
        dt = time.perf_counter() - t0
        n, h, w = pred.processed_images.shape[:3]
        del pred
        return dt, n, h * w

    # ---------------------------------------------------------------- warm-up
    warm_times = []
    for scene in use[: args.warmup]:
        dt, n, px = run_scene(scene)
        warm_times.append(dt)
        print(f"  warmup {scene:10s} {dt:7.2f}s  {n} views  {px} px/view", flush=True)

    prof_scenes = use[args.warmup:]
    if not prof_scenes:
        raise SystemExit("FATAL: no scenes left to profile")

    # ---------------------------------------------------------------- profile
    acts = [torch.profiler.ProfilerActivity.CPU]
    if args.device.startswith("cuda"):
        acts.append(torch.profiler.ProfilerActivity.CUDA)

    times: list[float] = []
    per_scene: list[dict] = []
    sched = torch.profiler.schedule(wait=0, warmup=0, active=len(prof_scenes), repeat=1)

    with torch.profiler.profile(
        activities=acts,
        schedule=sched,
        with_stack=args.stacks,
        record_shapes=False,
    ) as prof:
        for scene in prof_scenes:
            if args.device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats()
            dt, n, px = run_scene(scene)
            peak = (torch.cuda.max_memory_allocated() / 2**30
                    if args.device.startswith("cuda") else 0.0)
            times.append(dt)
            per_scene.append({"scene": scene, "seconds": round(dt, 3),
                              "views": n, "pixels": px, "peak_gib": round(peak, 2)})
            print(f"  scene  {scene:10s} {dt:7.2f}s  {n} views  "
                  f"{px} px/view  peak {peak:.1f} GiB", flush=True)
            prof.step()

    med = statistics.median(times)
    total = len(scenes)
    print(flush=True)
    print(f"per-scene  : median {med:.2f}s  min {min(times):.2f}s  max {max(times):.2f}s  "
          f"({len(times)} profiled)", flush=True)
    print(f"all {total} scenes: {med * total / 60:.1f} min (GPU only, excludes model load "
          f"{time.perf_counter() - t_load:.0f}s)", flush=True)

    key = ("self_cuda_time_total" if args.device.startswith("cuda")
           else "self_cpu_time_total")
    print("\n" + prof.key_averages().table(sort_by=key, row_limit=30), flush=True)
    prof.export_chrome_trace(args.trace)
    print(f"trace      : {args.trace} ({os.path.getsize(args.trace) / 1e6:.1f} MB)", flush=True)

    with open(args.out_json, "w") as f:
        json.dump({
            "model": args.model,
            "process_res": args.process_res,
            "process_res_method": args.process_res_method,
            "max_views": args.max_views,
            "warmup_scenes": use[: args.warmup],
            "warmup_seconds": [round(x, 3) for x in warm_times],
            "scenes": per_scene,
            "median_seconds": round(med, 3),
            "total_scenes_found": total,
            "estimated_total_seconds": round(med * total, 1),
        }, f, indent=2)
    print(f"summary    : {args.out_json}", flush=True)
    print(f"log        : {log_path}", flush=True)


if __name__ == "__main__":
    main()
