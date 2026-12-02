#!/usr/bin/env python3
"""
Make figures from the results saved by evaluate.py. This doesn't need a GPU.

    python make_figures.py --eval ~/TinyML/eval/sa12_10ep_val \\
        --train-log ~/TinyML/runs/sa12_10ep/metrics.jsonl \\
        --speed ~/TinyML/student_test/student_results.json \\
        --cpu-speed ~/TinyML/cpu_speed/cpu_results.json

Figures saved in <eval>/figures:
    depth_maps.png           depth and error maps, from low to high student error
    accuracy.png             DA3 and the student against ground truth
    error_distribution.png   how much the error varies between images
    training_curves.png      losses and validation error (needs --train-log)
    speed.png                GPU encoder and depth-head times (needs --speed)
    speed_cpu.png            the same times on a CPU (needs --cpu-speed)
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save files without opening a window
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import NullFormatter, ScalarFormatter

# each model keeps the same color in every figure.
DA3_COLOR, STUDENT_COLOR, TRAIN_COLOR = "#257de0", "#f47230", "#00b894"
ENCODER_COLOR, HEAD_COLOR = "#6a4ce2", "#c2c2c2"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
INVALID_COLOR = "#9c9c9c"
DEPTH_CMAP = LinearSegmentedColormap.from_list(
    "depth", ["#f3f9ff", "#9dc8f7", "#338ced", "#1757ac", "#071f42"])
ERROR_CMAP = LinearSegmentedColormap.from_list(
    "error", ["#ffffff", "#fbc4a4", "#f47230", "#a83c0b", "#481803"])
MAX_ERROR = 20  # largest error shown in the error maps (%)

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": AXIS,
    "axes.titlesize": 11, "axes.titlecolor": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.axisbelow": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "xtick.color": MUTED, "ytick.color": MUTED,
    "legend.frameon": False, "lines.linewidth": 2, "lines.solid_capstyle": "round",
    "figure.constrained_layout.use": True, "savefig.dpi": 200,
})


def save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print(f"saved {path}")


def use_log_axis(axis, ticks: list[float]) -> None:
    """
    Use a log scale with plain numbers as its tick labels.
    """
    axis.axes.set(**{f"{axis.axis_name}scale": "log"})
    axis.set_ticks(ticks)
    axis.set_major_formatter(ScalarFormatter())
    axis.set_minor_formatter(NullFormatter())


def plot_depth_maps(examples: dict[str, np.ndarray], split: str, path: Path) -> None:
    """
    Show one example per row. Each row's depth maps use the same color range.
    """
    count = len(examples["rgb"])
    fig, axes = plt.subplots(
        count, 8, figsize=(17, 2.75 * count + 0.8), squeeze=False,
        gridspec_kw={"width_ratios": [1, 1, 1, 1, 0.05, 1, 1, 0.05]})
    titles = {0: "Image", 1: "Ground truth", 2: "DA3", 3: "Student",
              5: "DA3 error", 6: "Student error"}
    for col, title in titles.items():
        axes[0, col].set_title(title)

    for row in range(count):
        gt, valid = examples["gt"][row], examples["valid"][row]
        low, high = np.percentile(gt[valid], [2, 98])
        axes[row, 0].imshow(examples["rgb"][row])
        for col, name in ((1, "gt"), (2, "da3"), (3, "student")):
            values = np.ma.masked_where(~valid, examples[name][row])
            depth_image = axes[row, col].imshow(values, cmap=DEPTH_CMAP, vmin=low, vmax=high)
        for col, name in ((5, "da3"), (6, "student")):
            error = 100 * np.abs(examples[name][row] - gt) / np.where(valid, gt, 1)
            error_image = axes[row, col].imshow(np.ma.masked_where(~valid, error),
                                                cmap=ERROR_CMAP, vmin=0, vmax=MAX_ERROR)
        for col in titles:
            axes[row, col].set(xticks=[], yticks=[], facecolor=INVALID_COLOR)
            axes[row, col].spines[:].set_visible(False)
        fig.colorbar(depth_image, cax=axes[row, 4], extend="both").set_label("Depth (m)")
        fig.colorbar(error_image, cax=axes[row, 7], extend="max").set_label("Error (%)")

        percentile = int(examples["percentile"][row])
        name = {50: "Median error", 100: "Highest error"}.get(
            percentile, f"{percentile}th percentile")
        axes[row, 0].set_ylabel(
            f"{name}\nscene {examples['scene_id'][row]}, frame {examples['frame_id'][row]}\n"
            f"AbsRel: student {examples['student_abs_rel'][row]:.3f},\n"
            f"DA3 {examples['da3_abs_rel'][row]:.3f}", color=INK, fontsize=9)
    fig.suptitle(f"Depth on {split} images, ordered by student AbsRel against ground truth\n"
                 "Predictions use per-image median scaling. Gray means no valid depth.")
    save(fig, path)


def plot_accuracy(results: dict, path: Path) -> None:
    metrics = results["metrics"]
    panels = (("abs_rel", "AbsRel (lower is better)"), ("rmse", "RMSE in m (lower is better)"),
              ("delta1", "δ1 (higher is better)"))
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
    for ax, (metric, title) in zip(axes, panels):
        values = [metrics["da3_vs_gt"][metric], metrics["student_vs_gt"][metric]]
        bars = ax.bar(["DA3", "Student"], values, width=0.4,
                      color=[DA3_COLOR, STUDENT_COLOR])
        ax.bar_label(bars, fmt="%.4f", padding=3, color=INK)
        ax.set(title=title, xlim=(-0.6, 1.6), ylim=(0, 1.15 * max(values)))
        ax.grid(axis="y")
    fig.suptitle(f"Accuracy against ground truth ({results['images_with_gt']:,} "
                 f"{results.get('label', results['split'])} images, "
                 "per-image median scaling)")
    save(fig, path)


def plot_error_distribution(rows: list[dict[str, str]], split: str, path: Path) -> None:
    """
    For each AbsRel, show the share of images with that error or less.
    """
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for name, label, color in (("da3_vs_gt_abs_rel", "DA3", DA3_COLOR),
                               ("student_vs_gt_abs_rel", "Student", STUDENT_COLOR)):
        values = np.sort([float(row[name]) for row in rows if row[name]])
        share = 100 * np.arange(1, len(values) + 1) / len(values)
        ax.plot(values, share, color=color, label=f"{label} (median {np.median(values):.3f})")
    use_log_axis(ax.xaxis, [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5])
    ax.set(title=f"AbsRel against ground truth for each {split} image",
           xlabel="AbsRel (log scale)", ylabel="Images with this error or less (%)",
           ylim=(0, 101))
    ax.grid()
    ax.legend(loc="lower right")
    save(fig, path)


def plot_training(log_path: Path, path: Path) -> None:
    with open(log_path) as f:
        records = [json.loads(line) for line in f if line.strip()]
    train = [r for r in records if r["type"] == "train"]
    val = [r for r in records if r["type"] == "val"]
    if not train or not val:
        print("skipped training_curves.png: the log needs training and validation results")
        return
    steps_per_epoch = train[0]["step"] / train[0]["epoch"]
    train_x = [r["epoch"] for r in train]
    val_x = [r["step"] / steps_per_epoch for r in val]

    def plot_val(ax, name: str, label: str, color: str) -> None:
        ax.plot(val_x, [r[name] for r in val], color=color, label=label, marker="o",
                markersize=6, markeredgecolor="white", markeredgewidth=1)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, name, title in ((axes[0], "feature", "Feature loss"),
                            (axes[1], "depth", "Depth loss (log scale)")):
        ax.plot(train_x, [r[name] for r in train], color=TRAIN_COLOR, label="Training")
        plot_val(ax, f"{name}_loss", "Validation", STUDENT_COLOR)
        ax.set_title(title)
    use_log_axis(axes[1].yaxis, [0.02, 0.05, 0.1, 0.2, 0.5])
    plot_val(axes[2], "vs_gt_abs_rel", "Student", STUDENT_COLOR)
    plot_val(axes[2], "teacher_vs_gt_abs_rel", "DA3", DA3_COLOR)
    axes[2].set(title="Validation AbsRel against ground truth", ylim=(0, None))
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid()
        ax.legend()
    fig.suptitle("Training progress (validation during training used a subset of images)")
    save(fig, path)


def plot_speed(speed_path: Path, path: Path) -> None:
    with open(speed_path) as f:
        data = json.load(f)
    by_batch = data["speed_by_batch_size"]
    sizes = sorted(by_batch, key=int)
    longest = max(times["teacher_encoder"]["ms_per_image"]
                  + times["depth_only_head"]["ms_per_image"] for times in by_batch.values())
    # use seconds for long times, such as DA3's on a CPU.
    unit, divisor = ("s", 1000) if longest >= 1000 else ("ms", 1)
    longest /= divisor
    fig, axes = plt.subplots(1, len(sizes), figsize=(max(8, 5.5 * len(sizes)), 3.2),
                             squeeze=False)
    for ax, size in zip(axes[0], sizes):
        times = by_batch[size]
        encoders = np.array([times["teacher_encoder"]["ms_per_image"],
                             times["student_encoder"]["ms_per_image"]]) / divisor
        head = times["depth_only_head"]["ms_per_image"] / divisor
        labels = ["DA3", "Student"]
        ax.barh(labels, encoders, height=0.4, color=ENCODER_COLOR, edgecolor="white",
                label="Encoder (student includes adapters)")
        ax.barh(labels, [head, head], left=encoders, height=0.4, color=HEAD_COLOR,
                edgecolor="white", label="Depth-only head")
        for y, total in enumerate(encoders + head):
            ax.text(total + 0.015 * longest, y, f"{total:.1f} {unit}", va="center")
        ax.invert_yaxis()
        ax.set(title=f"Batch size {size}: {times['full_model_speedup']:.1f}× faster overall",
               xlabel=f"Time per image ({unit})", xlim=(0, 1.2 * longest))
        ax.grid(axis="x")
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncols=2)
    device = data.get("device") or data["gpu"]
    fig.suptitle(f"Inference time, {data['image_size'][0]}×{data['image_size'][1]} "
                 f"images\n{device}")
    save(fig, path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval", type=Path, required=True,
                        help="folder saved by evaluate.py")
    parser.add_argument("--train-log", type=Path, help="metrics.jsonl saved by train.py")
    parser.add_argument("--speed", type=Path,
                        help="GPU results saved by test_student.py or benchmark_speed.py")
    parser.add_argument("--cpu-speed", type=Path,
                        help="CPU results saved by benchmark_cpu.py or benchmark_speed.py")
    args = parser.parse_args()

    folder = args.eval.expanduser()
    figures = folder / "figures"
    figures.mkdir(exist_ok=True)
    with open(folder / "results.json") as f:
        results = json.load(f)
    with open(folder / "per_image.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    with np.load(folder / "examples.npz") as data:
        examples = {name: data[name] for name in data.files}

    # older results don't have a label.
    label = results.get("label", results["split"])
    plot_depth_maps(examples, label, figures / "depth_maps.png")
    plot_accuracy(results, figures / "accuracy.png")
    plot_error_distribution(rows, label, figures / "error_distribution.png")
    for source, plot, name in ((args.train_log, plot_training, "training_curves.png"),
                               (args.speed, plot_speed, "speed.png"),
                               (args.cpu_speed, plot_speed, "speed_cpu.png")):
        if source is None or not source.expanduser().is_file():
            print(f"skipped {name}: its input file wasn't given or doesn't exist ({source})")
        else:
            plot(source.expanduser(), figures / name)


if __name__ == "__main__":
    main()
