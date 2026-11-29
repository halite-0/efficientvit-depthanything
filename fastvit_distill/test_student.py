#!/usr/bin/env python3
"""
Check the FastViT student before adding the training losses.

Checks the depth-only head, student output shapes, fused FastViT and gradients
through the frozen head. Also measures size and speed for DA3 and the student
with the same settings. The student isn't trained yet, so this doesn't
measure its accuracy. A GPU is required.

    python test_student.py --root ~/TinyML/data/ase_raw --out ~/TinyML/student_test
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from ase_dataset import IMAGENET_MEAN, IMAGENET_STD, ASEDataset, select_frames
from da3_teacher import DEFAULT_MODEL, DA3Teacher
from fastvit_student import DEFAULT_STUDENT, FastViTStudent, fuse_for_inference

GIB = 2**30


def count_params(*modules: torch.nn.Module) -> float:
    """
    Return the total number of parameters in millions.
    """
    return sum(p.numel() for module in modules for p in module.parameters()) / 1e6


def relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    """
    Return the mean absolute difference divided by the mean absolute value.
    """
    actual, expected = actual.float(), expected.float()
    return ((actual - expected).abs().mean() / expected.abs().mean()).item()


def check_normalization(model_name: str) -> None:
    """
    Check that FastViT expects the same image normalization as DA3.
    """
    import timm

    cfg = timm.models.get_pretrained_cfg(model_name)
    if cfg is None:
        raise SystemExit(f"FATAL: timm has no settings for {model_name}")
    print(f"timm {timm.__version__}  {model_name}: mean={cfg.mean} std={cfg.std}")
    pairs = list(zip(cfg.mean, IMAGENET_MEAN)) + list(zip(cfg.std, IMAGENET_STD))
    if any(abs(a - b) > 1e-4 for a, b in pairs):
        raise SystemExit("FATAL: FastViT and DA3 expect different image normalization")
    print("image normalization matches DA3: PASS")


def benchmark(function, runs: int, warmup: int) -> tuple[float, float]:
    """
    Time a GPU function. Return its median time (ms) and extra memory (GiB).

    Extra memory is the peak during the timed runs minus the memory already in
    use, such as model weights and inputs. It includes the function's outputs.
    """
    for _ in range(warmup):
        function()
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(runs):
        torch.cuda.synchronize()
        start = time.perf_counter()
        # don't keep the output, so it's freed before the next run.
        function()
        torch.cuda.synchronize()
        times.append(1000 * (time.perf_counter() - start))
    return statistics.median(times), (torch.cuda.max_memory_allocated() - before) / GIB


def run_student(student: FastViTStudent, images: torch.Tensor) -> list[torch.Tensor]:
    """
    Run the student in mixed precision and return features in DA3's scale.
    """
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    with torch.autocast("cuda", dtype=dtype):
        features = student(images)
    return student.denormalize(features)


def check_gradients(student: FastViTStudent, teacher: DA3Teacher, images: torch.Tensor,
                    target: torch.Tensor, head_chunk: int) -> None:
    """
    Check that a depth loss reaches every student weight but no teacher weight.

    This simple loss is only for testing. Step 5 adds the real losses.
    """
    height, width = images.shape[-2:]
    student.train()
    student.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    depth, _ = teacher.decode(run_student(student, images), height, width, head_chunk)
    loss = (depth.clamp(min=1e-6).log() - target.clamp(min=1e-6).log()).abs().mean()
    loss.backward()
    peak = torch.cuda.max_memory_allocated() / GIB

    missing, bad, zero = [], [], []
    for name, param in student.named_parameters():
        if param.grad is None:
            missing.append(name)
        elif not torch.isfinite(param.grad).all():
            bad.append(name)
        elif not param.grad.any():
            zero.append(name)
    teacher_grads = sum(p.grad is not None for p in teacher.parameters())
    student.zero_grad(set_to_none=True)
    student.eval()

    print(f"test loss={loss.item():.4f}  peak memory={peak:.1f} GiB "
          f"({images.shape[0]} images, including all models on the GPU)")
    print(f"student weights: {len(missing)} with no gradient, {len(bad)} with NaN or "
          f"infinite gradients, {len(zero)} with all-zero gradients")
    for label, names in (("no gradient", missing), ("NaN/infinite", bad), ("zero", zero)):
        if names:
            print(f"  {label}: {names[:5]}")
    print(f"teacher weights with gradients: {teacher_grads}")
    if missing or bad or teacher_grads or not torch.isfinite(loss):
        raise SystemExit("FATAL: the gradient check failed")
    print("gradients: PASS")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True,
                        help="folder that contains the numbered scene folders")
    parser.add_argument("--out", type=Path, default=Path("student_test"))
    parser.add_argument("--teacher", default=DEFAULT_MODEL)
    parser.add_argument("--student", default=DEFAULT_STUDENT,
                        help="timm model name, such as fastvit_sa24.apple_dist_in1k")
    parser.add_argument("--batch-size", type=int, default=49)
    parser.add_argument("--head-chunk", type=int, default=4,
                        help="images sent through the depth head at a time")
    parser.add_argument("--grad-images", type=int, default=4,
                        help="images used for the gradient check")
    parser.add_argument("--num-workers", type=int, default=8)
    args = parser.parse_args()
    if min(args.batch_size, args.head_chunk, args.grad_images) < 1 or args.num_workers < 0:
        parser.error("batch size, head chunk and gradient images must be at least 1, "
                     "and workers can't be negative")
    if not torch.cuda.is_available():
        raise SystemExit("FATAL: no GPU found. Run this in a GPU session.")

    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    gpu = torch.cuda.get_device_properties(0)
    print(f"gpu: {gpu.name} ({gpu.total_memory / GIB:.0f} GiB)  torch: {torch.__version__}")

    print("\n== Image normalization ==")
    check_normalization(args.student)

    # training images, so val and test stay untouched.
    dataset = ASEDataset(args.root.expanduser(), split="train", load_depth=False)
    indices = select_frames(range(len(dataset)), args.batch_size)
    batch = next(iter(DataLoader(Subset(dataset, indices), batch_size=args.batch_size,
                                 num_workers=args.num_workers)))
    images = batch["image"].to(device)
    height, width = images.shape[-2:]
    print(f"\nloaded {images.shape[0]} training images: {tuple(images.shape)}", flush=True)

    teacher = DA3Teacher(args.teacher).to(device)
    with torch.no_grad():
        teacher_features = teacher.encode(images)

        print("\n== Depth-only head vs. full head ==")
        full = teacher.decode(teacher_features, height, width, args.head_chunk, full_head=True)
        short = teacher.decode(teacher_features, height, width, args.head_chunk)
        head_errors = [relative_error(s, f) for s, f in zip(short, full)]
        print(f"relative difference: depth={head_errors[0]:.2e}  "
              f"confidence={head_errors[1]:.2e}")
        if not max(head_errors) < 1e-4:
            raise SystemExit("FATAL: skipping the ray prediction changes the output")
        print("same output: PASS", flush=True)
        target = short[0]
        del full, short

        print("\n== Student outputs ==")
        student = FastViTStudent(args.student, out_dim=teacher_features[0].shape[-1],
                                 num_outputs=len(teacher_features)).to(device).eval()
        info = student.backbone.feature_info
        print(f"FastViT stages: channels={info.channels()}  strides={info.reduction()}")
        # temporary values from this batch. Step 5 will use the training set.
        student.set_feature_stats(
            torch.stack([f.mean(dim=(0, 1)) for f in teacher_features]),
            torch.stack([f.flatten(0, 1).std(dim=0) for f in teacher_features]))

        student_features = run_student(student, images)
        for layer, ours, theirs in zip(teacher.out_layers, student_features, teacher_features):
            print(f"layer {layer}: student={tuple(ours.shape)}  teacher={tuple(theirs.shape)}")
            if ours.shape != theirs.shape or not torch.isfinite(ours).all():
                raise SystemExit("FATAL: student output has the wrong shape, or NaN or "
                                 "infinite values")
        depth, _ = teacher.decode(student_features, height, width, args.head_chunk)
        if depth.shape != target.shape or not torch.isfinite(depth).all():
            raise SystemExit("FATAL: depth from the student features is invalid")
        print(f"depth from student features: {tuple(depth.shape)}")
        print("student outputs: PASS", flush=True)
        del student_features, depth

        print("\n== Fused FastViT ==")
        fused = fuse_for_inference(student)
        sample = images[:min(4, images.shape[0])]
        # compare in fp32, so mixed-precision rounding doesn't affect the result.
        fused_errors = [relative_error(a, b) for a, b in zip(fused(sample), student(sample))]
        print(f"largest relative difference: {max(fused_errors):.2e}")
        if not max(fused_errors) < 1e-2:
            raise SystemExit("FATAL: fusing FastViT changes its output too much")
        print("same output: PASS")

        sizes = {
            "teacher_encoder": count_params(teacher.backbone),
            "student_fastvit": count_params(student.backbone),
            "student_adapters": count_params(student) - count_params(student.backbone),
            "student_total": count_params(student),
            "student_total_fused": count_params(fused),
            "full_head": count_params(teacher.head),
            "depth_only_head": teacher.depth_head_params() / 1e6,
        }
        print("\n== Parameters (millions) ==")
        for name, value in sizes.items():
            print(f"{name:20}: {value:8.1f}")

        print("\n== Speed (median) and extra memory ==", flush=True)
        speed: dict[str, dict] = {}
        # time full batches and one image at a time.
        for size, runs, warmup in ((images.shape[0], 5, 2), (1, 30, 10)):
            if str(size) in speed:
                continue
            x = images[:size]
            # use teacher features for both head tests. They're the same size
            # as the student's, so the head takes the same amount of work.
            features = [f[:size] for f in teacher_features]
            tests = {
                "teacher_encoder": lambda: teacher.encode(x),
                "student_encoder": lambda: run_student(fused, x),
                "full_head": lambda: teacher.decode(features, height, width,
                                                    args.head_chunk, full_head=True),
                "depth_only_head": lambda: teacher.decode(features, height, width,
                                                          args.head_chunk),
            }
            results = {}
            print(f"batch size {size}:")
            for name, function in tests.items():
                milliseconds, memory = benchmark(function, runs, warmup)
                results[name] = {"ms_per_image": milliseconds / size, "extra_gib": memory}
                print(f"  {name:16}: {milliseconds / size:8.2f} ms/image, "
                      f"+{memory:.1f} GiB", flush=True)

            def total(encoder: str, head: str) -> float:
                return results[encoder]["ms_per_image"] + results[head]["ms_per_image"]

            # use the same depth-only head for both models.
            results["encoder_speedup"] = (results["teacher_encoder"]["ms_per_image"]
                                          / results["student_encoder"]["ms_per_image"])
            results["full_model_speedup"] = (total("teacher_encoder", "depth_only_head")
                                             / total("student_encoder", "depth_only_head"))
            print(f"  speedup: encoder {results['encoder_speedup']:.1f}x, encoder + "
                  f"depth-only head {results['full_model_speedup']:.1f}x")
            speed[str(size)] = results

    # free memory before the gradient check.
    del fused, teacher_features, features, tests
    torch.cuda.empty_cache()
    print("\n== Gradients through the frozen head ==")
    count = min(args.grad_images, images.shape[0])
    try:
        check_gradients(student, teacher, images[:count], target[:count], args.head_chunk)
    except torch.cuda.OutOfMemoryError as exc:
        raise SystemExit(f"FATAL: out of GPU memory. Try a smaller --grad-images.\n{exc}")

    with open(out / "student_results.json", "w") as f:
        json.dump({
            "teacher": args.teacher,
            "student": args.student,
            "gpu": gpu.name,
            "image_size": [height, width],
            "head_chunk": args.head_chunk,
            "head_relative_difference": head_errors,
            "fused_relative_difference": max(fused_errors),
            "params_m": sizes,
            "speed_by_batch_size": speed,
        }, f, indent=2)
    print(f"\nAll student checks passed. Results are in {out}")


if __name__ == "__main__":
    main()
