"""Deliverable 3: CPU latency vs view count (scene 400, frames 0..N-1 per forward pass; 700x700, fp32, 8 threads, encoder + depth-only head).
Left: seconds per image; right: seconds for the whole N-view forward pass. One shared legend on the right; the N=16 values are labelled.
DA3-GIANT is the teacher timed in RepViT's job (EPYC 9474F). Each student was timed in its own job.
Source: results/latency_vs_views.csv   -> deliverables/3_latency/latency.png (+ a copy of the CSV, latency.csv)

  python deliverables/code/make_latency_plot.py
"""
import csv
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 18, "axes.titlesize": 22, "axes.labelsize": 20, "xtick.labelsize": 18, "ytick.labelsize": 18,
                     "legend.fontsize": 19, "axes.linewidth": 1.4})      # poster-sized text
ROOT = Path(__file__).resolve().parents[2]
# (model, job it was timed in) -> legend label, color, plot kwargs, label offset (points) for the N=16 value. DA3-GIANT = the one timed in RepViT's job.
STYLE = {("DA3-GIANT", "repvit_m2_3"): ("DA3-GIANT (teacher)", "#7f7f7f", dict(marker="o", ms=10, lw=3.5, zorder=1), (-8, 12)),
         ("repvit_m2_3", "repvit_m2_3"): ("RepViT", "#4C78A8", dict(marker="o", ms=16, lw=7, zorder=2, alpha=0.9), (-142, 12)),
         ("tinyvit_21m", "tinyvit_21m"): ("TinyViT", "#F58518", dict(marker="s", ms=9, lw=3, zorder=4), (-8, 12)),
         ("fastvit_sa24", "fastvit_sa24"): ("FastViT", "#54A24B", dict(marker="D", ms=10, lw=3.5, zorder=3), (-75, 12)),
         ("efficientvit_b2", "efficientvit_b2"): ("EfficientViT", "#B279A2", dict(marker="^", ms=10, lw=3.5, zorder=3), (-209, 12))}
rows = list(csv.DictReader(open(ROOT / "results/latency_vs_views.csv")))
fig, ax = plt.subplots(1, 2, figsize=(19, 6.6))
PANELS = [(ax[0], "total_ms_per_image", "latency per image (s)", "per image"), (ax[1], "total_ms", "latency per forward pass (s)", "whole N-view pass")]
for a, key, ylab, title in PANELS:
    top = 0
    for (model, job), (label, color, kw, off) in STYLE.items():
        rs = sorted((r for r in rows if r["model"] == model and r["timed_with"] == job), key=lambda r: int(r["views"]))
        if not rs:
            continue
        xs, ys = [int(r["views"]) for r in rs], [float(r[key]) / 1000 for r in rs]
        a.plot(xs, ys, color=color, label=label, **kw)
        a.annotate(f"{ys[-1]:.1f}" if ys[-1] < 100 else f"{ys[-1]:.0f}", (xs[-1], ys[-1]), textcoords="offset points", xytext=off,
                   ha="right", va="bottom", fontsize=19, fontweight="bold", color=color)
        top = max(top, max(ys))
    a.set_ylim(0, top * 1.2)                                             # room for the labels above the points
    a.set_xticks([1, 2, 4, 8, 16]); a.set_xlim(0, 17)
    a.set_xlabel("view count N (frames per scene)"); a.set_ylabel(ylab); a.set_title(title, fontsize=22, fontweight="bold"); a.grid(alpha=0.3)
handles, labels = ax[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="center right", bbox_to_anchor=(0.995, 0.5), frameon=True, handlelength=2.2)
fig.suptitle("CPU latency vs view count (700x700, 8 threads, fp32, depth-only head)", fontsize=24, fontweight="bold", x=0.40)
fig.text(0.40, 0.003, "Scene 400, first N frames. DA3-GIANT (shown), RepViT and EfficientViT: AMD EPYC 9474F.\n"
         "FastViT and TinyViT ran on a different CPU (EPYC 9654), so their raw seconds are not directly comparable with the others.", ha="center", fontsize=13, color="#444")
fig.tight_layout(rect=(0, 0.07, 0.79, 1))
out = ROOT / "deliverables/3_latency"
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "latency.png", dpi=140)
shutil.copy(ROOT / "results/latency_vs_views.csv", out / "latency.csv")
print("wrote", out / "latency.png", "and latency.csv")
