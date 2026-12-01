#!/usr/bin/env python3
"""Benchmark and profile Depth Anything 3 on DTU scenes.

Expected dataset layout:
    <root>/Rectified/<scene>/*.{png,jpg,jpeg}
    <root>/Cameras/...                 (not consumed by DA3 inference here)

Two separate passes are provided:
  * benchmark: unprofiled end-to-end latency and CUDA memory measurements
  * profile:   torch.profiler CPU/CUDA operator trace for one representative
               configuration; profiling overhead is NOT used as benchmark latency

Example:
    python profile_da3_dtu.py \
        --root /path/to/dtu \
        --model depth-anything/DA3-GIANT \
        --mode both

The benchmark defaults to sweeping resolutions 518, 840, 1024 and view counts
4, 8, 16, 32, 49. The profiler defaults to one scene at 840px / 49 views.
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
from contextlib import nullcontext
from typing import Any

import torch
import os

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import torch

torch.set_num_threads(4)
torch.set_num_interop_threads(1)

import cv2
cv2.setNumThreads(1)

IMAGE_PATTERNS = ("*.png", "*.jpg", "*.jpeg", "*.PNG", "*.JPG", "*.JPEG")


class Tee:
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


def parse_int_list(value: str) -> list[int]:
    try:
        values = [int(x.strip()) for x in value.split(",") if x.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected comma-separated integers: {value}") from exc
    if not values or any(x <= 0 for x in values):
        raise argparse.ArgumentTypeError("Values must be positive integers")
    return sorted(set(values))


def find_scenes(root: str) -> list[str]:
    rect = os.path.join(root, "Rectified")
    if not os.path.isdir(rect):
        raise SystemExit(f"FATAL: {rect} not found (expected <root>/Rectified/<scene>/*)")
    scenes = sorted(
        d for d in os.listdir(rect)
        if os.path.isdir(os.path.join(rect, d))
    )
    return scenes


def scene_images(root: str, scene: str) -> list[str]:
    folder = os.path.join(root, "Rectified", scene)
    files: list[str] = []
    for pattern in IMAGE_PATTERNS:
        files.extend(glob.glob(os.path.join(folder, pattern)))
    files = sorted(set(files))
    if not files:
        raise SystemExit(f"FATAL: no supported images in {folder}")
    return files


def select_views(paths: list[str], count: int) -> list[str]:
    """Select count views spread uniformly through the sorted scene listing."""
    if count > len(paths):
        raise SystemExit(
            f"FATAL: requested {count} views, but scene has only {len(paths)} images"
        )
    if count == len(paths):
        return paths
    # Integer indexing includes the first and last available views.
    indices = [round(i * (len(paths) - 1) / (count - 1)) for i in range(count)] if count > 1 else [0]
    return [paths[i] for i in indices]


def sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)


def cuda_memory(device: str, baseline_allocated: int | None = None) -> dict[str, float]:
    if not device.startswith("cuda"):
        return {"peak_allocated_gib": 0.0, "peak_reserved_gib": 0.0,
                "incremental_peak_allocated_gib": 0.0}
    gib = float(2**30)
    baseline = (torch.cuda.memory_allocated(device) if baseline_allocated is None
                else baseline_allocated)
    peak_alloc = torch.cuda.max_memory_allocated(device)
    peak_reserved = torch.cuda.max_memory_reserved(device)
    return {
        "peak_allocated_gib": peak_alloc / gib,
        "peak_reserved_gib": peak_reserved / gib,
        "incremental_peak_allocated_gib": max(0, peak_alloc - baseline) / gib,
    }


def load_model(model_id: str, device: str):
    from depth_anything_3.api import DepthAnything3

    t0 = time.perf_counter()
    model = DepthAnything3.from_pretrained(model_id).to(device).eval()
    sync(device)
    return model, time.perf_counter() - t0


def infer_once(model, paths: list[str], process_res: int, process_res_method: str, device: str):
    """Run one inference and return elapsed time plus output metadata."""
    sync(device)
    baseline_allocated = torch.cuda.memory_allocated(device) if device.startswith("cuda") else None
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    try:
        with torch.inference_mode():
            pred = model.inference(
                paths,
                process_res=process_res,
                process_res_method=process_res_method,
            )
    except torch.cuda.OutOfMemoryError as exc:
        raise SystemExit(
            f"FATAL: CUDA OOM with {len(paths)} views at process_res={process_res}. "
            "Try fewer views or a smaller resolution.\n" + str(exc)
        ) from exc
    sync(device)
    elapsed = time.perf_counter() - t0

    processed_shape = list(pred.processed_images.shape)
    n, h, w = processed_shape[:3]
    output_shapes: dict[str, Any] = {}
    for name in ("depth", "depth_conf", "extrinsics", "intrinsics", "points", "conf"):
        value = getattr(pred, name, None)
        if value is not None and hasattr(value, "shape"):
            output_shapes[name] = list(value.shape)

    memory = cuda_memory(device, baseline_allocated)
    del pred
    return {
        "seconds": elapsed,
        "views": int(n),
        "processed_shape": processed_shape,
        "pixels_per_view": int(h * w),
        "output_shapes": output_shapes,
        **memory,
    }


def run_benchmark(args, model, scenes: list[str]) -> dict[str, Any]:
    resolutions = args.process_res_list
    view_counts = args.view_counts
    records: list[dict[str, Any]] = []

    print("\n=== UNPROFILED BENCHMARK ===", flush=True)
    print(f"resolutions : {resolutions}", flush=True)
    print(f"view counts : {view_counts}", flush=True)
    print(f"repeats     : {args.repeats}", flush=True)

    # Warm up once per configuration on the first scene. This run is not recorded.
    warm_scene = scenes[0]
    warm_paths_all = scene_images(args.root, warm_scene)
    for resolution in resolutions:
        for view_count in view_counts:
            warm_paths = select_views(warm_paths_all, view_count)
            print(f"warmup: scene={warm_scene}, views={view_count}, res={resolution}", flush=True)
            infer_once(model, warm_paths, resolution, args.process_res_method, args.device)

    for scene in scenes:
        all_paths = scene_images(args.root, scene)
        for resolution in resolutions:
            for view_count in view_counts:
                paths = select_views(all_paths, view_count)
                run_records = []
                for repeat in range(args.repeats):
                    result = infer_once(
                        model, paths, resolution, args.process_res_method, args.device
                    )
                    run_records.append(result)
                    print(
                        f"benchmark {scene:>10s} views={result['views']:>3} "
                        f"res={resolution:>4} repeat={repeat + 1}/{args.repeats} "
                        f"{result['seconds']:.3f}s "
                        f"{result['views'] / result['seconds']:.2f} img/s "
                        f"peak={result['peak_allocated_gib']:.2f} GiB",
                        flush=True,
                    )
                latencies = [r["seconds"] for r in run_records]
                records.append({
                    "scene": scene,
                    "requested_views": view_count,
                    "process_res": resolution,
                    "process_res_method": args.process_res_method,
                    "views": run_records[-1]["views"],
                    "processed_shape": run_records[-1]["processed_shape"],
                    "pixels_per_view": run_records[-1]["pixels_per_view"],
                    "output_shapes": run_records[-1]["output_shapes"],
                    "latency_seconds_each_run": [round(x, 4) for x in latencies],
                    "median_latency_seconds": round(statistics.median(latencies), 4),
                    "images_per_second": round(
                        run_records[-1]["views"] / statistics.median(latencies), 3
                    ),
                    "peak_allocated_gib_max": round(
                        max(r["peak_allocated_gib"] for r in run_records), 3
                    ),
                    "peak_reserved_gib_max": round(
                        max(r["peak_reserved_gib"] for r in run_records), 3
                    ),
                    "incremental_peak_allocated_gib_max": round(
                        max(r["incremental_peak_allocated_gib"] for r in run_records), 3
                    ),
                })

    return {
        "mode": "benchmark",
        "scenes": scenes,
        "resolutions": resolutions,
        "view_counts": view_counts,
        "repeats": args.repeats,
        "records": records,
    }


def run_profiler(args, model, scenes: list[str]) -> dict[str, Any]:
    scene = args.profile_scene or scenes[0]
    if scene not in scenes:
        raise SystemExit(f"FATAL: profile scene {scene!r} not found among selected scenes")
    paths = select_views(scene_images(args.root, scene), args.profile_views)

    print("\n=== TORCH PROFILER PASS ===", flush=True)
    print(
        f"scene={scene}, views={len(paths)}, process_res={args.profile_res}, "
        f"method={args.process_res_method}", flush=True
    )
    # A separate unprofiled warmup avoids mixing first-use costs into the trace.
    warm = infer_once(
        model, paths, args.profile_res, args.process_res_method, args.device
    )
    print(f"profiler warmup (unprofiled): {warm['seconds']:.3f}s", flush=True)

    activities = [torch.profiler.ProfilerActivity.CPU]
    if args.device.startswith("cuda"):
        activities.append(torch.profiler.ProfilerActivity.CUDA)

    sync(args.device)
    profile_baseline_allocated = (
        torch.cuda.memory_allocated(args.device) if args.device.startswith("cuda") else None
    )
    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(args.device)
    t0 = time.perf_counter()
    with torch.profiler.profile(
        activities=activities,
        record_shapes=True,
        profile_memory=True,
        with_stack=args.stacks,
    ) as prof:
        with torch.inference_mode(), torch.profiler.record_function("da3.model_inference"):
            pred = model.inference(
                paths,
                process_res=args.profile_res,
                process_res_method=args.process_res_method,
            )
        sync(args.device)
    elapsed_profiled = time.perf_counter() - t0
    processed_shape = list(pred.processed_images.shape)
    del pred

    memory = cuda_memory(args.device, profile_baseline_allocated)
    sort_key = "self_cuda_time_total" if args.device.startswith("cuda") else "self_cpu_time_total"
    table = prof.key_averages().table(sort_by=sort_key, row_limit=args.profile_rows)
    print("\n" + table, flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.trace)) or ".", exist_ok=True)
    prof.export_chrome_trace(args.trace)
    print(f"trace: {args.trace} ({os.path.getsize(args.trace) / 1e6:.1f} MB)", flush=True)

    # Save a text table alongside the trace for convenient inspection.
    table_path = os.path.splitext(args.trace)[0] + "_operators.txt"
    with open(table_path, "w", encoding="utf-8") as f:
        f.write(table + "\n")

    return {
        "mode": "profile",
        "scene": scene,
        "views": len(paths),
        "process_res": args.profile_res,
        "process_res_method": args.process_res_method,
        "processed_shape": processed_shape,
        "profiled_wall_seconds_including_profiler_overhead": round(elapsed_profiled, 4),
        "unprofiled_warmup_seconds": round(warm["seconds"], 4),
        "memory": memory,
        "trace": args.trace,
        "operator_table": table_path,
        "note": (
            "Profiler wall time includes profiler overhead and must not be compared with "
            "unprofiled benchmark latency. API-level profiling labels the full inference; "
            "operator names/shapes help locate kernels, but semantic module attribution "
            "requires instrumenting DA3 internals."
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="DTU root containing Rectified/ and optionally Cameras/")
    ap.add_argument("--model", default="depth-anything/DA3-GIANT", help="Hugging Face repo id or local model directory")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--mode", choices=["benchmark", "profile", "both"], default="both")
    ap.add_argument("--scenes", type=int, default=5, help="number of sorted scenes to use")
    ap.add_argument("--scene-names", default="", help="optional comma-separated explicit scene names")
    ap.add_argument("--process-res-method", default="upper_bound_resize",
                    choices=["upper_bound_resize", "lower_bound_resize", "upper_bound_crop", "lower_bound_crop"])
    ap.add_argument("--process-res-list", type=parse_int_list, default=[518, 840, 1024],
                    help="benchmark resolutions, comma-separated")
    ap.add_argument("--view-counts", type=parse_int_list, default=[4, 8, 16, 32, 49],
                    help="benchmark views per scene, comma-separated")
    ap.add_argument("--repeats", type=int, default=3, help="unprofiled repetitions per benchmark configuration")
    ap.add_argument("--profile-res", type=int, default=840, help="single resolution used in profiler pass")
    ap.add_argument("--profile-views", type=int, default=49, help="single view count used in profiler pass")
    ap.add_argument("--profile-scene", default="", help="scene name for profiler pass; defaults to first selected scene")
    ap.add_argument("--profile-rows", type=int, default=40, help="operator rows in printed/saved summary")
    ap.add_argument("--trace", default="dtu_da3_giant_trace.json")
    ap.add_argument("--out-json", default="dtu_da3_profile.json")
    ap.add_argument("--log", default="", help="log file; defaults beside --out-json")
    ap.add_argument("--stacks", action="store_true", help="record Python stacks (larger/slower trace)")
    args = ap.parse_args()

    if args.scenes <= 0 or args.repeats <= 0 or args.profile_views <= 0 or args.profile_res <= 0:
        ap.error("--scenes, --repeats, --profile-views and --profile-res must be positive")
    if args.profile_rows <= 0:
        ap.error("--profile-rows must be positive")

    log_path = args.log or os.path.join(
        os.path.dirname(os.path.abspath(args.out_json)), "dtu_da3_profile.log"
    )
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    log_file = open(log_path, "w", buffering=1, encoding="utf-8")

    def restore_streams():
        sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
        try:
            log_file.flush()
            log_file.close()
        except Exception:
            pass

    atexit.register(restore_streams)
    sys.stdout = Tee(sys.__stdout__, log_file)
    sys.stderr = Tee(sys.__stderr__, log_file)

    if args.device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise SystemExit("FATAL: CUDA device requested but CUDA is unavailable")
        props = torch.cuda.get_device_properties(args.device)
        print(f"GPU: {props.name} ({props.total_memory / 2**30:.1f} GiB)", flush=True)

    all_scenes = find_scenes(args.root)
    if args.scene_names.strip():
        requested = [x.strip() for x in args.scene_names.split(",") if x.strip()]
        missing = sorted(set(requested) - set(all_scenes))
        if missing:
            raise SystemExit(f"FATAL: requested scene(s) not found: {missing}")
        scenes = requested
    else:
        scenes = all_scenes[:args.scenes]
    if not scenes:
        raise SystemExit(f"FATAL: no scenes found under {args.root}/Rectified")

    print(f"model       : {args.model}", flush=True)
    print(f"device      : {args.device}", flush=True)
    print(f"scenes      : {len(scenes)} selected: {scenes}", flush=True)
    print(f"log         : {log_path}", flush=True)
    for scene in scenes:
        n = len(scene_images(args.root, scene))
        print(f"  {scene}: {n} images", flush=True)

    model, load_seconds = load_model(args.model, args.device)
    print(f"model load  : {load_seconds:.2f}s", flush=True)

    output: dict[str, Any] = {
        "model": args.model,
        "device": args.device,
        "gpu_name": torch.cuda.get_device_name(args.device) if args.device.startswith("cuda") else None,
        "model_load_seconds": round(load_seconds, 3),
        "dataset_root": os.path.abspath(args.root),
        "selected_scenes": scenes,
        "process_res_method": args.process_res_method,
    }
    if args.mode in ("benchmark", "both"):
        output["benchmark"] = run_benchmark(args, model, scenes)
    if args.mode in ("profile", "both"):
        output["profiler"] = run_profiler(args, model, scenes)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(f"\nsummary JSON: {args.out_json}", flush=True)
    print(f"log         : {log_path}", flush=True)


if __name__ == "__main__":
    main()
