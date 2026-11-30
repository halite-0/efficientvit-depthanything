#!/usr/bin/env python3
"""
Test memory, speed and learning before the first real training run.

1. Run full training updates with different micro-batch sizes, to see which
   ones fit in GPU memory and how fast they are.
2. Overfit a few training images, with BatchNorm updating and frozen. Both
   losses should drop a lot.

This uses the same training code as train.py, but doesn't save any weights. A
GPU that supports bf16 is required.

    python test_training.py --root ~/TinyML/data/ase_raw \\
        --stats ~/TinyML/feature_stats.pt --out ~/TinyML/training_test
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from ase_dataset import ASEDataset, select_frames
from da3_teacher import DEFAULT_MODEL, DA3Teacher
from depth_metrics import image_metrics
from distill_loss import DistillConfig, backward_in_chunks, compute_losses
from fastvit_student import DEFAULT_STUDENT, FastViTStudent
from feature_stats import load_feature_stats
from train import learning_rate, make_optimizer, set_train_mode, train_step

GIB = 2**30


def update(student: FastViTStudent, optimizer: torch.optim.Optimizer,
           clip_grad: float) -> None:
    """
    Clip the gradients and update the student's weights.
    """
    grad_norm = nn.utils.clip_grad_norm_(student.parameters(), clip_grad)
    if not torch.isfinite(grad_norm):
        raise SystemExit("FATAL: the gradients have NaN or infinite values")
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def time_updates(make_student, teacher, images, valid, config, args,
                 micro_batch: int) -> dict:
    """
    Run one warmup update, then a few timed ones.

    The warmup also creates AdamW's saved values, so the peak includes them.
    """
    student = make_student()
    optimizer = make_optimizer(student, args.lr, args.weight_decay)
    set_train_mode(student, freeze_bn=False)
    start = 0.0
    for step in range(args.timed_updates + 1):
        train_step(student, teacher, images, valid, config, micro_batch)
        update(student, optimizer, args.clip_grad)
        torch.cuda.synchronize()
        if step == 0:
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
    return {
        "fits": True,
        "seconds_per_update": (time.perf_counter() - start) / args.timed_updates,
        "peak_gib": torch.cuda.max_memory_allocated() / GIB,
        "reserved_gib": torch.cuda.max_memory_reserved() / GIB,
    }


def test_memory(make_student, teacher, images, valid, config, args,
                updates_per_epoch: int) -> dict:
    print(f"\n== Memory and speed ({images.shape[0]} images per update) ==")
    results = {}
    for micro_batch in args.micro_batches:
        try:
            result = time_updates(make_student, teacher, images, valid, config, args,
                                  micro_batch)
        except torch.cuda.OutOfMemoryError:
            result = {"fits": False}
        # free everything, including memory left over after running out.
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        results[str(micro_batch)] = result
        if result["fits"]:
            hours = result["seconds_per_update"] * updates_per_epoch / 3600
            result["hours_per_epoch"] = hours
            print(f"groups of {micro_batch:>2}: peak {result['peak_gib']:.1f} GiB "
                  f"({result['reserved_gib']:.1f} GiB reserved)  "
                  f"{result['seconds_per_update']:.2f}s/update  "
                  f"{hours:.2f} hours/epoch  {10 * hours:.1f} hours for 10 epochs",
                  flush=True)
        else:
            print(f"groups of {micro_batch:>2}: doesn't fit", flush=True)
    print("(times don't include data loading, validation or saving checkpoints)")
    return results


@torch.no_grad()
def measure(student, teacher, images, features, depth, valid, config) -> dict[str, float]:
    """
    Compare the student with DA3 in eval mode, as at inference time.
    """
    student.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        outputs = student(images)
    # use weights of 1, so both losses are always measured.
    losses = compute_losses(student, teacher, outputs, features, depth, valid,
                            DistillConfig(1.0, 1.0, config.head_chunk))
    height, width = images.shape[-2:]
    predicted, _ = teacher.decode(student.denormalize(outputs), height, width,
                                  config.head_chunk)
    abs_rel = [image_metrics(p, d, v)["abs_rel"] for p, d, v in zip(predicted, depth, valid)]
    return {"feature": losses["feature"].item(), "depth": losses["depth"].item(),
            "abs_rel_vs_teacher": sum(abs_rel) / len(abs_rel)}


def overfit(make_student, teacher, images, valid, config, args, freeze_bn: bool) -> dict:
    name = "frozen" if freeze_bn else "updating"
    print(f"\n== Overfit {images.shape[0]} images (BatchNorm {name}) ==")
    height, width = images.shape[-2:]
    # these images don't change, so DA3 only needs to run once.
    with torch.no_grad():
        features = teacher.encode(images)
        depth, _ = teacher.decode(features, height, width, config.head_chunk)

    student = make_student()
    optimizer = make_optimizer(student, args.lr, args.weight_decay)
    initial = measure(student, teacher, images, features, depth, valid, config)
    for step in range(args.overfit_steps):
        set_train_mode(student, freeze_bn)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step, args.overfit_steps, args.lr)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = student(images)
        losses = backward_in_chunks(student, teacher, outputs, features, depth, valid, config)
        del outputs
        update(student, optimizer, args.clip_grad)
        if step == 0 or (step + 1) % 50 == 0:
            print(f"update {step + 1:>4}: feature={losses['feature'].item():.4f}  "
                  f"depth={losses['depth'].item():.4f}  (train mode)", flush=True)

    final = measure(student, teacher, images, features, depth, valid, config)
    print("eval mode, before -> after:")
    for metric in initial:
        print(f"  {metric}: {initial[metric]:.4f} -> {final[metric]:.4f}")

    # the student's 384-channel neck may not be able to match every feature, so
    # the feature loss doesn't need to drop as much as the depth loss.
    passed = (final["feature"] < 0.7 * initial["feature"]
              and final["depth"] < 0.2 * initial["depth"])
    print(f"feature loss down at least 30% and depth loss down at least 80%: "
          f"{'PASS' if passed else 'FAIL'}")
    return {"initial": initial, "final": final, "passed": passed}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True,
                        help="folder that contains the numbered scene folders")
    parser.add_argument("--stats", type=Path, required=True,
                        help="file saved by feature_stats.py")
    parser.add_argument("--out", type=Path, default=Path("training_test"))
    parser.add_argument("--teacher", default=DEFAULT_MODEL)
    parser.add_argument("--student", default=DEFAULT_STUDENT)
    parser.add_argument("--alpha", type=float, default=1.0, help="feature loss weight")
    parser.add_argument("--beta", type=float, default=1.0, help="depth loss weight")
    parser.add_argument("--batch-size", type=int, default=49)
    parser.add_argument("--micro-batches", type=int, nargs="+", default=[49, 25, 7],
                        help="group sizes to test")
    parser.add_argument("--head-chunk", type=int, default=4)
    parser.add_argument("--timed-updates", type=int, default=3)
    parser.add_argument("--overfit-images", type=int, default=4)
    parser.add_argument("--overfit-steps", type=int, default=300)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--clip-grad", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=8)
    args = parser.parse_args()
    if min(args.batch_size, args.timed_updates, args.overfit_images, args.overfit_steps,
           *args.micro_batches) < 1:
        parser.error("batch sizes, image counts and step counts must be at least 1")
    if args.overfit_images > args.batch_size:
        parser.error("--overfit-images can't be more than --batch-size")
    try:
        config = DistillConfig(args.alpha, args.beta, args.head_chunk)
    except ValueError as exc:
        parser.error(str(exc))
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("FATAL: this needs a GPU that supports bf16, such as an L40S.")

    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    gpu = torch.cuda.get_device_properties(0)
    print(f"gpu: {gpu.name} ({gpu.total_memory / GIB:.0f} GiB)  torch: {torch.__version__}")

    dataset = ASEDataset(args.root.expanduser(), split="train", load_depth=False)
    indices = select_frames(range(len(dataset)), args.batch_size)
    batch = next(iter(DataLoader(Subset(dataset, indices), batch_size=args.batch_size,
                                 num_workers=args.num_workers)))
    images, valid = batch["image"].cuda(), batch["image_valid"].cuda()
    print(f"loaded {images.shape[0]} training images: {tuple(images.shape)}", flush=True)

    teacher = DA3Teacher(args.teacher).cuda()

    def make_student() -> FastViTStudent:
        # every test starts with the same weights.
        torch.manual_seed(0)
        student = FastViTStudent(args.student,
                                 out_dim=2 * teacher.backbone.pretrained.embed_dim,
                                 num_outputs=len(teacher.out_layers))
        stats = load_feature_stats(args.stats.expanduser(), student, args.teacher,
                                   teacher.out_layers)
        if stats["image_size"] != dataset.camera.size:
            raise SystemExit("FATAL: the feature statistics used a different image size")
        return student.cuda()

    memory = test_memory(make_student, teacher, images, valid, config, args,
                         len(dataset) // args.batch_size)

    # choose images spread across the batch, so they come from different scenes.
    chosen = select_frames(range(images.shape[0]), args.overfit_images)
    few_images, few_valid = images[chosen], valid[chosen]
    del images, valid
    overfit_results = {
        name: overfit(make_student, teacher, few_images, few_valid, config, args, freeze_bn)
        for name, freeze_bn in (("bn_updating", False), ("bn_frozen", True))
    }

    with open(out / "training_test_results.json", "w") as f:
        json.dump({
            "gpu": gpu.name, "teacher": args.teacher, "student": args.student,
            "alpha": args.alpha, "beta": args.beta, "lr": args.lr,
            "batch_size": args.batch_size, "head_chunk": args.head_chunk,
            "memory": memory, "overfit": overfit_results,
        }, f, indent=2)
    print(f"\nTraining tests finished. Results are in {out}")


if __name__ == "__main__":
    main()
