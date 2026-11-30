#!/usr/bin/env python3
"""
Train the FastViT student to match DA3 on ASE.

DA3 is frozen and runs during training. With --resume, the same command starts
a new run or continues from <out>/last.pt. Each job saves its progress and
stops before its time limit. A GPU that supports bf16 is required.

    python train.py --root ~/TinyML/data/ase_raw --stats ~/TinyML/feature_stats.pt \\
        --out ~/TinyML/runs/sa12 --micro-batch 7 --freeze-bn --resume

Files saved in <out>:
    last.pt        latest checkpoint, used to continue training
    best.pt        student with the lowest validation AbsRel against DA3
    metrics.jsonl  training and validation results
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import replace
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

GIB = 2**30


def set_train_mode(student: FastViTStudent, freeze_bn: bool) -> None:
    """
    Switch to train mode, with the option to freeze BatchNorm's statistics.

    Frozen layers use their saved mean and variance instead of the batch's.
    Their scale and shift weights can still train.
    """
    student.train()
    if freeze_bn:
        for module in student.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()


def make_optimizer(student: FastViTStudent, lr: float,
                   weight_decay: float) -> torch.optim.AdamW:
    """
    Create AdamW, without weight decay on biases, norms and other 1D weights.
    """
    decay = [p for p in student.parameters() if p.ndim > 1]
    no_decay = [p for p in student.parameters() if p.ndim <= 1]
    return torch.optim.AdamW([{"params": decay, "weight_decay": weight_decay},
                              {"params": no_decay, "weight_decay": 0.0}], lr=lr)


def learning_rate(step: int, total_steps: int, base_lr: float) -> float:
    """
    Warm up over the first 5% of steps (500 at most), then decay to 1% of base_lr.
    """
    warmup = max(1, min(500, total_steps // 20))
    if step < warmup:
        return base_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    return base_lr * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * progress)))


def train_step(student: FastViTStudent, teacher: DA3Teacher, images: torch.Tensor,
               valid: torch.Tensor, config: DistillConfig,
               micro_batch: int) -> dict[str, torch.Tensor]:
    """
    Calculate gradients for one batch, processing micro_batch images at a time.

    This doesn't update the weights. Each group counts in proportion to its
    size, so the combined gradient is an average over the batch. If BatchNorm
    isn't frozen, each group uses its own statistics.
    """
    batch, (height, width) = images.shape[0], images.shape[-2:]
    averages: dict[str, torch.Tensor] = {}
    for start in range(0, batch, micro_batch):
        x = images[start:start + micro_batch]
        mask = valid[start:start + micro_batch]
        share = x.shape[0] / batch

        teacher_features = teacher.encode(x)
        teacher_depth = None
        if config.beta > 0:
            with torch.no_grad():
                teacher_depth, _ = teacher.decode(teacher_features, height, width,
                                                  config.head_chunk)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = student(x)
        losses = backward_in_chunks(student, teacher, outputs, teacher_features,
                                    teacher_depth, mask, config, loss_scale=share)
        for name, value in losses.items():
            averages[name] = averages.get(name, 0) + value * share
        # free this group's memory before starting the next one.
        del outputs, teacher_features, teacher_depth
    return averages


@torch.no_grad()
def evaluate(student: FastViTStudent, teacher: DA3Teacher, loader: DataLoader,
             config: DistillConfig, micro_batch: int) -> dict[str, float]:
    """
    Compare the student with DA3, and both models with the ground truth.

    All accuracy metrics use per-image median scaling and give each image equal
    weight. This leaves the student in eval mode.
    """
    student.eval()
    feature_only = replace(config, alpha=1.0, beta=0.0)
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}

    def add(name: str, value: float, count: int = 1) -> None:
        sums[name] = sums.get(name, 0.0) + value * count
        counts[name] = counts.get(name, 0) + count

    for batch in loader:
        for start in range(0, batch["image"].shape[0], micro_batch):
            part = slice(start, start + micro_batch)
            images = batch["image"][part].cuda(non_blocking=True)
            inside = batch["image_valid"][part].cuda(non_blocking=True)
            gt = batch["depth"][part].cuda(non_blocking=True)
            gt_valid = batch["depth_valid"][part].cuda(non_blocking=True)
            height, width = images.shape[-2:]

            teacher_features = teacher.encode(images)
            teacher_depth, _ = teacher.decode(teacher_features, height, width,
                                              config.head_chunk)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                outputs = student(images)
            depth, _ = teacher.decode(student.denormalize(outputs), height, width,
                                      config.head_chunk)

            feature = compute_losses(student, teacher, outputs, teacher_features, None,
                                     inside, feature_only)["feature"]
            log_error = (depth.clamp(min=1e-6).log()
                         - teacher_depth.clamp(min=1e-6).log()).abs()
            add("feature_loss", feature.item(), images.shape[0])
            add("depth_loss", log_error[inside].mean().item(), images.shape[0])

            for i in range(images.shape[0]):
                comparisons = {"vs_teacher": (depth[i], teacher_depth[i], inside[i])}
                if gt_valid[i].any():
                    comparisons["vs_gt"] = (depth[i], gt[i], gt_valid[i])
                    comparisons["teacher_vs_gt"] = (teacher_depth[i], gt[i], gt_valid[i])
                for name, (pred, target, mask) in comparisons.items():
                    for metric, value in image_metrics(pred, target, mask).items():
                        add(f"{name}_{metric}", value)
            del outputs, teacher_features, teacher_depth, depth
    return {name: total / counts[name] for name, total in sums.items()}


def epoch_order(num_images: int, epoch: int, seed: int) -> list[int]:
    """
    Return the shuffled image order for an epoch.

    It depends only on the seed and epoch, so a resumed job continues with the
    next batch instead of repeating or skipping images.
    """
    generator = torch.Generator().manual_seed(seed + epoch)
    return torch.randperm(num_images, generator=generator).tolist()


def save_file(data: dict, path: Path) -> None:
    """
    Save to a temporary file first, so an interruption can't damage the old one.
    """
    temporary = path.with_suffix(".tmp")
    torch.save(data, temporary)
    temporary.replace(path)


def write_log(path: Path, record: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True,
                        help="folder that contains the numbered scene folders")
    parser.add_argument("--stats", type=Path, required=True,
                        help="file saved by feature_stats.py")
    parser.add_argument("--out", type=Path, required=True, help="folder for this run")
    parser.add_argument("--resume", action="store_true",
                        help="continue from last.pt if it exists")
    parser.add_argument("--teacher", default=DEFAULT_MODEL)
    parser.add_argument("--student", default=DEFAULT_STUDENT)
    parser.add_argument("--alpha", type=float, default=1.0, help="feature loss weight")
    parser.add_argument("--beta", type=float, default=1.0, help="depth loss weight")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=0,
                        help="total updates for a short run (0 = use --epochs)")
    parser.add_argument("--batch-size", type=int, default=49,
                        help="images per update (the effective batch size)")
    parser.add_argument("--micro-batch", type=int, default=49,
                        help="images processed at a time before each update")
    parser.add_argument("--head-chunk", type=int, default=4,
                        help="images sent through the depth head at a time")
    parser.add_argument("--freeze-bn", action="store_true",
                        help="don't update BatchNorm's mean and variance")
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--clip-grad", type=float, default=1.0,
                        help="largest allowed gradient norm")
    parser.add_argument("--val-images", type=int, default=490,
                        help="evenly spaced validation images (0 = all)")
    parser.add_argument("--val-every", type=int, default=0,
                        help="updates between validations (0 = once per epoch)")
    parser.add_argument("--save-every", type=int, default=100,
                        help="updates between checkpoints")
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--time-limit", type=float, default=330,
                        help="minutes before saving and stopping (0 = no limit)")
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.micro_batch, args.save_every,
           args.log_every) < 1:
        parser.error("epochs, batch sizes, --save-every and --log-every must be at least 1")
    if min(args.max_steps, args.val_images, args.val_every, args.time_limit,
           args.num_workers, args.weight_decay) < 0:
        parser.error("step counts, image counts, time limit, workers and weight decay "
                     "can't be negative")
    if args.lr <= 0 or args.clip_grad <= 0:
        parser.error("--lr and --clip-grad must be greater than 0")
    return args


def main() -> None:
    job_start = time.perf_counter()
    args = parse_args()
    try:
        config = DistillConfig(args.alpha, args.beta, args.head_chunk)
    except ValueError as exc:
        raise SystemExit(f"FATAL: {exc}")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("FATAL: this needs a GPU that supports bf16, such as an L40S.")

    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    last_path, best_path, log_path = out / "last.pt", out / "best.pt", out / "metrics.jsonl"
    if not args.resume and (last_path.exists() or log_path.exists()):
        raise SystemExit(f"FATAL: {out} already has a run. Use --resume to continue it, "
                         "or choose a new --out folder.")
    torch.manual_seed(args.seed)

    root = args.root.expanduser()
    train_set = ASEDataset(root, split="train", load_depth=False)
    val_set = ASEDataset(root, split="val")
    val_indices = select_frames(range(len(val_set)), args.val_images or None)
    val_loader = DataLoader(Subset(val_set, val_indices), batch_size=args.batch_size,
                            num_workers=args.num_workers, pin_memory=True)
    steps_per_epoch = len(train_set) // args.batch_size
    if steps_per_epoch == 0:
        raise SystemExit("FATAL: there are fewer training images than --batch-size")
    total_steps = args.max_steps or args.epochs * steps_per_epoch
    val_every = args.val_every or steps_per_epoch

    # these must stay the same when a run is resumed.
    settings = {
        "teacher": args.teacher, "student": args.student,
        "alpha": args.alpha, "beta": args.beta,
        "batch_size": args.batch_size, "micro_batch": args.micro_batch,
        "freeze_bn": args.freeze_bn, "lr": args.lr,
        "weight_decay": args.weight_decay, "clip_grad": args.clip_grad,
        "total_steps": total_steps, "seed": args.seed,
        "train_images": len(train_set), "val_images": len(val_indices),
        "image_size": train_set.camera.size,
    }
    checkpoint = None
    if args.resume and last_path.exists():
        checkpoint = torch.load(last_path, map_location="cpu", weights_only=True)
        changed = [f"{name}: {checkpoint['settings'].get(name)} -> {value}"
                   for name, value in settings.items()
                   if checkpoint["settings"].get(name) != value]
        if changed:
            raise SystemExit("FATAL: these settings don't match the saved run:\n  "
                             + "\n  ".join(changed))

    print(f"gpu: {torch.cuda.get_device_name()}  torch: {torch.__version__}")
    print("settings:", json.dumps(settings))
    print(f"updates: {steps_per_epoch} per epoch, {total_steps} total", flush=True)

    teacher = DA3Teacher(args.teacher).cuda()
    student = FastViTStudent(args.student, pretrained=checkpoint is None,
                             out_dim=2 * teacher.backbone.pretrained.embed_dim,
                             num_outputs=len(teacher.out_layers))
    if checkpoint is None:
        stats = load_feature_stats(args.stats.expanduser(), student, args.teacher,
                                   teacher.out_layers)
        if stats["image_size"] != train_set.camera.size:
            raise SystemExit(f"FATAL: the feature statistics used {stats['image_size']}-pixel "
                             f"images, not {train_set.camera.size}")
    student = student.cuda()
    optimizer = make_optimizer(student, args.lr, args.weight_decay)
    step, best = 0, float("inf")
    if checkpoint is not None:
        # this also restores the feature statistics.
        student.load_state_dict(checkpoint["student"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        step, best = checkpoint["step"], checkpoint["best"]
        print(f"resumed from update {step}", flush=True)
        del checkpoint
    if step >= total_steps:
        print("Training is already finished.")
        return

    def save_last() -> None:
        save_file({"student": student.state_dict(), "optimizer": optimizer.state_dict(),
                   "step": step, "best": best, "settings": settings}, last_path)

    while step < total_steps:
        epoch, finished = divmod(step, steps_per_epoch)
        order = epoch_order(len(train_set), epoch, args.seed)
        remaining = order[finished * args.batch_size:steps_per_epoch * args.batch_size]
        loader = DataLoader(Subset(train_set, remaining), batch_size=args.batch_size,
                            num_workers=args.num_workers, pin_memory=True)

        recent: dict[str, float] = {}
        recent_steps, data_seconds = 0, 0.0
        window_start = wait_start = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        for batch in loader:
            images = batch["image"].cuda(non_blocking=True)
            valid = batch["image_valid"].cuda(non_blocking=True)
            data_seconds += time.perf_counter() - wait_start

            set_train_mode(student, args.freeze_bn)
            lr = learning_rate(step, total_steps, args.lr)
            for group in optimizer.param_groups:
                group["lr"] = lr
            losses = train_step(student, teacher, images, valid, config, args.micro_batch)
            grad_norm = nn.utils.clip_grad_norm_(student.parameters(), args.clip_grad)
            # stop before bad values reach the weights or the checkpoint.
            if not (torch.isfinite(losses["total"]) and torch.isfinite(grad_norm)):
                raise SystemExit(f"FATAL: update {step + 1} has a NaN or infinite loss or "
                                 "gradient. last.pt still has the last saved weights.")
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1

            recent_steps += 1
            values = {name: losses[name].item() for name in ("total", "feature", "depth")}
            values["grad_norm"] = grad_norm.item()  # before clipping
            for name, value in values.items():
                recent[name] = recent.get(name, 0.0) + value

            if step % args.log_every == 0 or step == total_steps:
                record = {name: value / recent_steps for name, value in recent.items()}
                record.update({
                    "type": "train", "step": step, "epoch": step / steps_per_epoch, "lr": lr,
                    "seconds_per_step": (time.perf_counter() - window_start) / recent_steps,
                    "data_seconds_per_step": data_seconds / recent_steps,
                    "peak_gib": torch.cuda.max_memory_allocated() / GIB,
                })
                write_log(log_path, record)
                print(f"update {step}/{total_steps}  total={record['total']:.4f}  "
                      f"feature={record['feature']:.4f}  depth={record['depth']:.4f}  "
                      f"grad={record['grad_norm']:.3f}  lr={lr:.2e}  "
                      f"{record['seconds_per_step']:.2f}s/update "
                      f"(data {record['data_seconds_per_step']:.2f}s)  "
                      f"peak={record['peak_gib']:.1f} GiB", flush=True)

            validated = step % val_every == 0 or step == total_steps
            if validated:
                results = evaluate(student, teacher, val_loader, config, args.micro_batch)
                write_log(log_path, {"type": "val", "step": step, **results})
                print(f"== validation at update {step} ({len(val_indices)} images) ==\n"
                      f"  losses: feature={results['feature_loss']:.4f}  "
                      f"depth={results['depth_loss']:.4f}")
                for label, name in (("student vs. DA3", "vs_teacher"),
                                    ("student vs. ground truth", "vs_gt"),
                                    ("DA3 vs. ground truth", "teacher_vs_gt")):
                    if f"{name}_abs_rel" in results:
                        print(f"  {label}: AbsRel={results[f'{name}_abs_rel']:.4f}  "
                              f"RMSE={results[f'{name}_rmse']:.4f}  "
                              f"delta1={results[f'{name}_delta1']:.4f}")
                if results["vs_teacher_abs_rel"] < best:
                    best = results["vs_teacher_abs_rel"]
                    save_file({"student": student.state_dict(), "step": step,
                               "settings": settings, "val": results}, best_path)
                    print("  saved best.pt")
                print(end="", flush=True)

            out_of_time = (args.time_limit > 0 and
                           time.perf_counter() - job_start > 60 * args.time_limit)
            if validated or out_of_time or step % args.save_every == 0 or step == total_steps:
                save_last()
            if step >= total_steps:
                break
            if out_of_time:
                print(f"\nTime limit reached. Saved update {step}/{total_steps}. "
                      "Run the same command with --resume to continue.")
                return

            # start a new set of averages after each log. Validation and
            # checkpoint time is only left out when it follows a log.
            if step % args.log_every == 0:
                recent, recent_steps, data_seconds = {}, 0, 0.0
                window_start = time.perf_counter()
                torch.cuda.reset_peak_memory_stats()
            wait_start = time.perf_counter()

    print(f"\nTraining finished: {step} updates. "
          f"Best validation AbsRel against DA3: {best:.4f}")


if __name__ == "__main__":
    main()
