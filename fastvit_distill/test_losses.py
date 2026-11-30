#!/usr/bin/env python3
"""
Check the distillation losses on a few training images.

Checks that a perfect student has almost no loss, that areas outside the image
are ignored, and that chunked and normal backpropagation match. Also compares
the size of each loss's gradients. Run feature_stats.py first. A GPU is
required. This doesn't train the student.

    python test_losses.py --root ~/TinyML/data/ase_raw \\
        --stats ~/TinyML/feature_stats.pt --out ~/TinyML/loss_test
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from ase_dataset import ASEDataset, select_frames
from da3_teacher import DEFAULT_MODEL, DA3Teacher
from distill_loss import DistillConfig, backward_in_chunks, compute_losses, patch_weights
from fastvit_student import DEFAULT_STUDENT, FastViTStudent
from feature_stats import load_feature_stats

GIB = 2**30


def collect_grads(student: FastViTStudent) -> torch.Tensor:
    """
    Copy all the student's gradients into one CPU vector, then clear them.
    """
    missing = [name for name, p in student.named_parameters() if p.grad is None]
    if missing:
        raise SystemExit(f"FATAL: weights with no gradient: {missing[:5]}")
    grads = torch.cat([p.grad.detach().float().flatten().cpu()
                       for p in student.parameters()])
    student.zero_grad(set_to_none=True)
    if not torch.isfinite(grads).all():
        raise SystemExit("FATAL: some gradients are NaN or infinite")
    return grads


def to_floats(losses: dict[str, torch.Tensor]) -> dict:
    return {name: value.tolist() for name, value in losses.items()}


def check_perfect_student(student, teacher, features, depth, valid, config) -> None:
    print("\n== Perfect student ==")
    losses = to_floats(compute_losses(student, teacher, student.normalize(features),
                                      features, depth, valid, config))
    print(f"feature={losses['feature']:.2e}  depth={losses['depth']:.2e}")
    if not (losses["feature"] < 1e-6 and losses["depth"] < 1e-3):
        raise SystemExit("FATAL: a perfect student should have almost no loss")
    print("almost no loss: PASS")


def check_masks(student, teacher, outputs, features, depth, valid, config) -> None:
    print("\n== Areas outside the image ==")
    outside = patch_weights(valid) == 0
    print(f"outside the image: {int(outside.sum())} patches, {int((~valid).sum())} pixels")
    if not outside.any() or valid.all():
        raise SystemExit("FATAL: these images have nothing outside the fisheye area to test")

    # test each loss by itself. Changing patch features would also change the
    # predicted depth nearby, so only change the target for the depth loss.
    feature_only = replace(config, alpha=1.0, beta=0.0)
    depth_only = replace(config, alpha=0.0, beta=1.0)
    changed_outputs = [torch.where(outside[..., None], f + 100, f) for f in outputs]
    changed_depth = torch.where(valid, depth, depth * 100)

    before = compute_losses(student, teacher, outputs, features, None, valid, feature_only)
    after = compute_losses(student, teacher, changed_outputs, features, None, valid,
                           feature_only)
    feature_change = abs((after["feature"] - before["feature"]).item())
    before = compute_losses(student, teacher, outputs, features, depth, valid, depth_only)
    after = compute_losses(student, teacher, outputs, features, changed_depth, valid,
                           depth_only)
    depth_change = abs((after["depth"] - before["depth"]).item())

    print(f"loss change: feature={feature_change:.2e}  depth={depth_change:.2e}")
    if not max(feature_change, depth_change) < 1e-5:
        raise SystemExit("FATAL: areas outside the image affect the loss")
    print("outside areas ignored: PASS")


def check_chunks(student, teacher, images, features, depth, valid, config) -> dict:
    """
    Compare normal and chunked backpropagation.

    This uses fp32 and eval mode, so mixed precision and BatchNorm updates
    don't cause differences.
    """
    print("\n== Normal vs. chunked backpropagation ==")
    grads, totals, peaks = {}, {}, {}
    for name in ("normal", "chunked"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        outputs = student(images)
        if name == "normal":
            losses = compute_losses(student, teacher, outputs, features, depth, valid, config)
            losses["total"].backward()
        else:
            losses = backward_in_chunks(student, teacher, outputs, features, depth, valid,
                                        config)
        peaks[name] = torch.cuda.max_memory_allocated() / GIB
        totals[name] = losses["total"].item()
        # free this run's memory before starting the next one.
        del outputs, losses
        grads[name] = collect_grads(student)
        print(f"{name:7}: loss={totals[name]:.6f}  peak memory={peaks[name]:.1f} GiB")

    loss_error = abs(totals["chunked"] - totals["normal"]) / abs(totals["normal"])
    grad_error = ((grads["chunked"] - grads["normal"]).norm() / grads["normal"].norm()).item()
    print(f"relative difference: loss={loss_error:.2e}  gradients={grad_error:.2e}")
    if not (loss_error < 1e-3 and grad_error < 1e-2):
        raise SystemExit("FATAL: chunked backpropagation doesn't match")
    print("same gradients: PASS")
    return {"loss_error": loss_error, "gradient_error": grad_error, "peak_gib": peaks}


def check_training_mode(student, teacher, images, features, depth, valid, config) -> dict:
    """
    Check gradients with bf16 and train mode, as in training.

    Also measures each loss's gradients separately, before applying alpha and beta.
    """
    print("\n== Losses and gradients (bf16, train mode) ==")
    # each run uses the same batch. Train mode uses that batch's BatchNorm
    # statistics, so the saved ones changing between runs won't matter.
    student.train()
    results = {}
    settings = {
        "feature only": replace(config, alpha=1.0, beta=0.0),
        "depth only": replace(config, alpha=0.0, beta=1.0),
        "combined": config,
    }
    for name, setting in settings.items():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = student(images)
        losses = to_floats(backward_in_chunks(student, teacher, outputs, features, depth,
                                              valid, setting))
        del outputs
        losses["gradient_norm"] = collect_grads(student).norm().item()
        results[name] = losses
        print(f"{name:12}: total={losses['total']:.4f}  feature={losses['feature']:.4f}  "
              f"depth={losses['depth']:.4f}  gradient norm={losses['gradient_norm']:.4f}")
    student.eval()

    layers = ", ".join(f"{layer}: {value:.4f}" for layer, value
                       in zip(teacher.out_layers, results["combined"]["layers"]))
    print(f"feature loss by layer: {layers}")
    ratio = (results["depth only"]["gradient_norm"]
             / max(results["feature only"]["gradient_norm"], 1e-12))
    print(f"depth gradient / feature gradient (before alpha and beta): {ratio:.2f}")
    results["depth_to_feature_gradient_ratio"] = ratio

    if any(p.grad is not None for p in teacher.parameters()):
        raise SystemExit("FATAL: the frozen teacher has gradients")
    print("finite student gradients, no teacher gradients: PASS")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True,
                        help="folder that contains the numbered scene folders")
    parser.add_argument("--stats", type=Path, required=True,
                        help="file saved by feature_stats.py")
    parser.add_argument("--out", type=Path, default=Path("loss_test"))
    parser.add_argument("--teacher", default=DEFAULT_MODEL)
    parser.add_argument("--student", default=DEFAULT_STUDENT)
    parser.add_argument("--alpha", type=float, default=1.0, help="feature loss weight")
    parser.add_argument("--beta", type=float, default=1.0, help="depth loss weight")
    parser.add_argument("--num-images", type=int, default=4)
    parser.add_argument("--head-chunk", type=int, default=1,
                        help="images sent through the depth head at a time")
    args = parser.parse_args()
    if min(args.num_images, args.head_chunk) < 1:
        parser.error("--num-images and --head-chunk must be at least 1")
    if min(args.alpha, args.beta) < 0 or args.alpha + args.beta == 0:
        parser.error("--alpha and --beta can't be negative or both be 0")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("FATAL: this needs a GPU that supports bf16, such as an L40S.")

    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    # use the same random adapter weights each time.
    torch.manual_seed(0)
    config = DistillConfig(args.alpha, args.beta, args.head_chunk)
    print(f"gpu: {torch.cuda.get_device_name()}  torch: {torch.__version__}")
    print(f"alpha={config.alpha}  beta={config.beta}  head_chunk={config.head_chunk}")

    dataset = ASEDataset(args.root.expanduser(), split="train", load_depth=False)
    indices = select_frames(range(len(dataset)), args.num_images)
    batch = next(iter(DataLoader(Subset(dataset, indices), batch_size=len(indices))))
    images, valid = batch["image"].to(device), batch["image_valid"].to(device)
    height, width = images.shape[-2:]
    print(f"loaded {images.shape[0]} training images: {tuple(images.shape)}", flush=True)

    teacher = DA3Teacher(args.teacher).to(device)
    with torch.no_grad():
        features = teacher.encode(images)
        depth, _ = teacher.decode(features, height, width, config.head_chunk)

    student = FastViTStudent(args.student, out_dim=features[0].shape[-1],
                             num_outputs=len(features))
    stats = load_feature_stats(args.stats.expanduser(), student, args.teacher,
                               teacher.out_layers)
    if stats["image_size"] != height:
        raise SystemExit(f"FATAL: the statistics used {stats['image_size']}-pixel images, "
                         f"but these are {height} pixels")
    student = student.to(device).eval()
    print(f"loaded feature statistics from {stats['num_images']} images "
          f"in {stats['num_scenes']} scenes")

    print("\n== Normalized teacher features ==")
    inside = patch_weights(valid) > 0
    for layer, feature in zip(teacher.out_layers, student.normalize(features)):
        values = feature[inside]
        print(f"layer {layer}: mean={values.mean().item():.3f}  std={values.std().item():.3f}  "
              f"largest absolute value={values.abs().max().item():.1f}")
    print("(mean should be near 0 and std near 1, but a few images won't match exactly)")

    with torch.no_grad():
        outputs = student(images)
        check_perfect_student(student, teacher, features, depth, valid, config)
        check_masks(student, teacher, outputs, features, depth, valid, config)
        del outputs

    try:
        chunk_results = check_chunks(student, teacher, images, features, depth, valid, config)
        training_results = check_training_mode(student, teacher, images, features, depth,
                                               valid, config)
    except torch.cuda.OutOfMemoryError as exc:
        raise SystemExit(f"FATAL: out of GPU memory. Try a smaller --num-images.\n{exc}")

    with open(out / "loss_results.json", "w") as f:
        json.dump({
            "teacher": args.teacher,
            "student": args.student,
            "alpha": config.alpha,
            "beta": config.beta,
            "num_images": images.shape[0],
            "head_chunk": config.head_chunk,
            "chunked_backward": chunk_results,
            "losses": training_results,
        }, f, indent=2)
    print(f"\nAll loss checks passed. Results are in {out}")


if __name__ == "__main__":
    main()
