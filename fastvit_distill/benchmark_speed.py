#!/usr/bin/env python3
"""
Compare DA3's and the trained student's speed on real test images.

This works on a GPU or CPU. Both models use the same images and frozen depth
head. The student is fused, and its encoder time includes the adapters and
converting the features back to DA3's scale. GPU encoders use bf16, and
everything else uses fp32. Times don't include loading the images or moving
them to the GPU.

    python benchmark_speed.py --device cuda --batch-sizes 1 49 \\
        --root ~/TinyML/data/ase_400_409 --scenes 400-409 --frames first --max-frames 20 \\
        --checkpoint ~/TinyML/runs/sa12_10ep/best.pt \\
        --out ~/TinyML/eval/400-409/speed_gpu.json

For a CPU, use --device cpu --threads 8 --num-images 10, and change --out.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from ase_dataset import FRAME_SELECTIONS, MAX_FRAMES_PER_SCENE, ASEDataset, select_frames
from benchmark_cpu import cpu_name
from da3_teacher import DA3Teacher
from evaluate import parse_scenes
from fastvit_student import FastViTStudent, fuse_for_inference

GIB = 2**30


def timed(function, device: torch.device):
    """
    Run a function. Return its result, time (ms) and extra GPU memory (GiB).

    Extra memory is the peak during the run minus the memory already in use,
    such as model weights and inputs. It's 0 on a CPU, where it isn't measured.
    """
    gpu = device.type == "cuda"
    before = 0
    if gpu:
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = function()
    if gpu:
        torch.cuda.synchronize()
    milliseconds = 1000 * (time.perf_counter() - start)
    memory = (torch.cuda.max_memory_allocated() - before) / GIB if gpu else 0.0
    return result, milliseconds, memory


@torch.no_grad()
def time_parts(student: FastViTStudent, teacher: DA3Teacher, images: torch.Tensor,
               head_chunk: int) -> dict[str, tuple[float, float]]:
    """
    Time each part of both models once. Return each part's time and memory.
    """
    device, (height, width) = images.device, images.shape[-2:]
    use_bf16 = device.type == "cuda"

    def run_student() -> list[torch.Tensor]:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            outputs = student(images)
        return student.denormalize(outputs)

    results = {}
    features, *results["teacher_encoder"] = timed(
        lambda: teacher.encode(images, mixed_precision=use_bf16), device)
    # both models' features are the same size, so the head takes the same
    # amount of work.
    for name, full_head in (("depth_only_head", False), ("full_head", True)):
        (depth, _), *results[name] = timed(
            lambda: teacher.decode(features, height, width, head_chunk,
                                   full_head=full_head), device)
    del features
    student_features, *results["student_encoder"] = timed(run_student, device)
    if not (torch.isfinite(depth).all()
            and all(torch.isfinite(f).all() for f in student_features)):
        raise SystemExit("FATAL: a model's output has NaN or infinite values")
    return results


def benchmark(student: FastViTStudent, teacher: DA3Teacher, images: torch.Tensor,
              batch_size: int, device: torch.device, args: argparse.Namespace) -> dict:
    """
    Time every full batch, repeating them if needed to reach --runs.
    """
    starts = range(0, images.shape[0] - batch_size + 1, batch_size)
    batches = [images[start:start + batch_size].to(device) for start in starts]
    for _ in range(args.warmup):
        time_parts(student, teacher, batches[0], args.head_chunk)

    num_runs = max(args.runs, len(batches))
    runs = [time_parts(student, teacher, batches[i % len(batches)], args.head_chunk)
            for i in range(num_runs)]
    results: dict = {"runs": num_runs, "different_images": len(batches) * batch_size}
    print(f"\n== Batch size {batch_size} (median of {num_runs} runs) ==")
    for name in ("teacher_encoder", "student_encoder", "depth_only_head", "full_head"):
        times = [run[name][0] / batch_size for run in runs]
        results[name] = {"ms_per_image": statistics.median(times),
                         "min_ms": min(times), "max_ms": max(times)}
        line = (f"{name:16}: {results[name]['ms_per_image']:9.2f} ms/image  "
                f"(range {min(times):.2f}-{max(times):.2f})")
        if device.type == "cuda":
            results[name]["extra_gib"] = max(run[name][1] for run in runs)
            line += f"  +{results[name]['extra_gib']:.1f} GiB"
        print(line, flush=True)

    da3, ours = (results[name]["ms_per_image"]
                 for name in ("teacher_encoder", "student_encoder"))
    results["encoder_speedup"] = da3 / ours
    print(f"encoder speedup: {results['encoder_speedup']:.1f}x")
    # the first one is the main result. The second one shows how much the head
    # affects the speedup.
    for head, key in (("depth_only_head", "full_model_speedup"),
                      ("full_head", "full_model_speedup_full_head")):
        time_head = results[head]["ms_per_image"]
        results[key] = (da3 + time_head) / (ours + time_head)
        print(f"encoder + {head}: DA3 {da3 + time_head:.1f} ms, "
              f"student {ours + time_head:.1f} ms, {results[key]:.1f}x faster")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True,
                        help="folder that contains only the test scenes")
    parser.add_argument("--scenes", type=parse_scenes, required=True,
                        help="expected scene IDs, such as 400-409 (stops if they don't match)")
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="best.pt saved by train.py")
    parser.add_argument("--out", type=Path, required=True, help="JSON file to save")
    parser.add_argument("--device", required=True, choices=["cuda", "cpu"])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1])
    parser.add_argument("--max-frames", type=int, default=MAX_FRAMES_PER_SCENE,
                        help="frames per scene to choose from (0 = all)")
    parser.add_argument("--frames", default="even", choices=FRAME_SELECTIONS,
                        help="evenly spaced frames, or the first ones in each scene")
    parser.add_argument("--num-images", type=int, default=49,
                        help="test images to time, spread evenly over the chosen frames")
    parser.add_argument("--runs", type=int, default=10, help="fewest timed runs")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--head-chunk", type=int, default=4,
                        help="images sent through the depth head at a time")
    parser.add_argument("--threads", type=int, default=8, help="CPU threads (CPU only)")
    args = parser.parse_args()
    if min(*args.batch_sizes, args.num_images, args.runs, args.head_chunk, args.threads) < 1:
        parser.error("batch sizes, image counts, --runs, --head-chunk and --threads must be "
                     "at least 1")
    if min(args.warmup, args.max_frames) < 0 or max(args.batch_sizes) > args.num_images:
        parser.error("--warmup and --max-frames can't be negative, and batch sizes can't be "
                     "more than --num-images")

    device = torch.device(args.device)
    if args.device == "cpu":
        torch.set_num_threads(args.threads)
        name = f"{cpu_name()}, {torch.get_num_threads()} threads"
    elif torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        name = torch.cuda.get_device_name()
    else:
        raise SystemExit("FATAL: --device cuda needs a GPU that supports bf16, such as an L40S.")
    print(f"device: {name}  torch: {torch.__version__}")

    checkpoint = torch.load(args.checkpoint.expanduser(), map_location="cpu",
                            weights_only=True)
    settings = checkpoint["settings"]
    dataset = ASEDataset(args.root.expanduser(), split="all",
                         size=settings["image_size"], load_depth=False,
                         max_frames_per_scene=args.max_frames or None,
                         frame_selection=args.frames)
    scenes = sorted({sample[0] for sample in dataset.samples})
    if scenes != args.scenes:
        raise SystemExit(f"FATAL: expected scenes {args.scenes}, but found {scenes}")
    if max(args.batch_sizes) > len(dataset):
        raise SystemExit(f"FATAL: there are only {len(dataset)} images")
    items = [dataset[i] for i in select_frames(range(len(dataset)), args.num_images)]
    images = torch.stack([item["image"] for item in items])
    print(f"loaded {len(items)} images from {len({item['scene_id'] for item in items})} "
          f"scenes: {tuple(images.shape)}", flush=True)

    teacher = DA3Teacher(settings["teacher"]).float().to(device)
    student = FastViTStudent(settings["student"], pretrained=False,
                             out_dim=2 * teacher.backbone.pretrained.embed_dim,
                             num_outputs=len(teacher.out_layers))
    student.load_state_dict(checkpoint["student"])
    student = fuse_for_inference(student.float().to(device))

    speed = {str(size): benchmark(student, teacher, images, size, device, args)
             for size in args.batch_sizes}

    out = args.out.expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        # this uses the same layout as test_student.py, so make_figures.py can
        # plot it.
        json.dump({
            "checkpoint": str(args.checkpoint), "step": checkpoint["step"],
            "teacher": settings["teacher"], "student": settings["student"],
            "device": name, "torch": torch.__version__,
            "encoder_precision": "bf16" if args.device == "cuda" else "fp32",
            "head_precision": "fp32", "fused": True,
            "image_size": list(images.shape[-2:]), "head_chunk": args.head_chunk,
            "warmup": args.warmup, "scenes": scenes,
            "max_frames_per_scene": args.max_frames or None, "frame_selection": args.frames,
            "images": [[item["scene_id"], item["frame_id"]] for item in items],
            "speed_by_batch_size": speed,
        }, f, indent=2)
    print(f"\nSpeed test finished. Results are in {out}")


if __name__ == "__main__":
    main()
