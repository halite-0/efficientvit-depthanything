#!/usr/bin/env python3
"""
Compare DA3's and the student's CPU speed, one image at a time.

Both models use fp32, the same number of threads and the same depth-only head.
The student is fused. Its encoder time includes the adapters and converting
the features back to DA3's scale. Times don't include data loading. The GPU
tests use bf16 encoders, so don't treat CPU and GPU times as a hardware
comparison.

    python benchmark_cpu.py --root ~/TinyML/data/ase_raw --threads 8 \\
        --checkpoint ~/TinyML/runs/sa12_10ep/best.pt --out ~/TinyML/cpu_speed
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import torch

from ase_dataset import ASEDataset
from da3_teacher import DA3Teacher
from depth_metrics import image_metrics
from fastvit_student import FastViTStudent, fuse_for_inference


def cpu_name() -> str:
    """
    Return the CPU model on Linux, or a general name if it isn't available.
    """
    info = Path("/proc/cpuinfo")
    if info.is_file():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def benchmark(function, runs: int, warmup: int) -> dict[str, float]:
    """
    Return the median, fastest and slowest times in ms, after the warmup runs.
    """
    times = []
    for run in range(warmup + runs):
        start = time.perf_counter()
        function()
        if run >= warmup:
            times.append(1000 * (time.perf_counter() - start))
    return {"ms_per_image": statistics.median(times), "min_ms": min(times),
            "max_ms": max(times)}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True,
                        help="folder that contains the numbered scene folders")
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="best.pt saved by train.py")
    parser.add_argument("--out", type=Path, default=Path("cpu_speed"))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    args = parser.parse_args()
    if min(args.threads, args.runs) < 1 or args.warmup < 0:
        parser.error("--threads and --runs must be at least 1, and --warmup can't be negative")

    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    cpu = cpu_name()
    print(f"cpu: {cpu}  threads: {torch.get_num_threads()}  torch: {torch.__version__}")

    checkpoint = torch.load(args.checkpoint.expanduser(), map_location="cpu",
                            weights_only=True)
    settings = checkpoint["settings"]
    # a training image, so val and test stay untouched. Any image takes the
    # same amount of work.
    dataset = ASEDataset(args.root.expanduser(), split="train",
                         size=settings["image_size"], load_depth=False)
    item = dataset[len(dataset) // 2]
    image, inside = item["image"][None], item["image_valid"]
    height, width = image.shape[-2:]
    print(f"image: {tuple(image.shape)}, fp32", flush=True)

    teacher = DA3Teacher(settings["teacher"]).float()
    student = FastViTStudent(settings["student"], pretrained=False,
                             out_dim=2 * teacher.backbone.pretrained.embed_dim,
                             num_outputs=len(teacher.out_layers))
    student.load_state_dict(checkpoint["student"])
    student = fuse_for_inference(student).float()

    with torch.no_grad():
        def run_teacher() -> list[torch.Tensor]:
            return teacher.encode(image, mixed_precision=False)

        def run_student() -> list[torch.Tensor]:
            return student.denormalize(student(image))

        # make sure both models work on the CPU before timing them.
        features = run_teacher()
        da3_depth, _ = teacher.decode(features, height, width)
        depth, _ = teacher.decode(run_student(), height, width)
        if not (torch.isfinite(depth).all() and torch.isfinite(da3_depth).all()):
            raise SystemExit("FATAL: the predicted depth has NaN or infinite values")
        abs_rel = image_metrics(depth[0], da3_depth[0], inside)["abs_rel"]
        print(f"student vs. DA3 on this training image: AbsRel={abs_rel:.4f}")

        tests = {
            "teacher_encoder": run_teacher,
            "student_encoder": run_student,
            # both models' features are the same size, so the head takes the
            # same amount of work.
            "depth_only_head": lambda: teacher.decode(features, height, width),
        }
        print(f"\n== CPU speed (median of {args.runs} runs, batch size 1) ==", flush=True)
        results: dict = {}
        for name, function in tests.items():
            timing = benchmark(function, args.runs, args.warmup)
            results[name] = timing
            print(f"{name:16}: {timing['ms_per_image']:9.1f} ms  "
                  f"(range {timing['min_ms']:.1f}-{timing['max_ms']:.1f})", flush=True)

    da3_encoder, student_encoder, head = (results[name]["ms_per_image"] for name in tests)
    results["encoder_speedup"] = da3_encoder / student_encoder
    results["full_model_speedup"] = (da3_encoder + head) / (student_encoder + head)
    print(f"total: DA3 {da3_encoder + head:.1f} ms, student {student_encoder + head:.1f} ms")
    print(f"speedup: encoder {results['encoder_speedup']:.1f}x, encoder + depth-only head "
          f"{results['full_model_speedup']:.1f}x")

    with open(out / "cpu_results.json", "w") as f:
        # make_figures.py can plot this, because it uses the same layout as
        # test_student.py's results.
        json.dump({
            "teacher": settings["teacher"], "student": settings["student"],
            "device": f"{cpu}, {torch.get_num_threads()} threads",
            "torch": torch.__version__, "precision": "fp32",
            "image_size": [height, width], "runs": args.runs, "warmup": args.warmup,
            "student_vs_da3_abs_rel": abs_rel,
            "speed_by_batch_size": {"1": results},
        }, f, indent=2)
    print(f"\nCPU benchmark finished. Results are in {out}")


if __name__ == "__main__":
    main()
