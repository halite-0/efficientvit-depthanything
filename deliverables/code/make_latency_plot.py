"""Deliverable 3: CPU latency vs view count (views mode: one scene with N views per forward pass, 700x700, fp32, 8 threads, depth-only head).
Left: seconds per image; right: seconds for the whole N-view forward pass. DA3-GIANT, TinyViT, RepViT (FastViT is added when its sweep exists).
Source: results/compare/latency.csv (built by results/tools/build_results.py latency).   -> deliverables/3_latency/latency.png + latency.csv
"""
import csv
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
STYLE = {"da3_giant": ("DA3-GIANT (teacher)", "#7f7f7f"), "tinyvit": ("TinyViT", "#F58518"), "repvit": ("RepViT", "#4C78A8"), "fastvit": ("FastViT", "#54A24B")}
rows = list(csv.DictReader(open(ROOT / "results/compare/latency.csv")))
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for a, key, ylab, title in [(ax[0], "per_image_ms", "latency per image (s)", "per image"), (ax[1], "forward_ms", "latency per forward pass (s)", "whole N-view pass")]:
    for m, (label, color) in STYLE.items():
        rs = sorted((r for r in rows if r["model"] == m), key=lambda r: int(r["n_views"]))
        if rs:
            ax_x, ax_y = [int(r["n_views"]) for r in rs], [float(r[key]) / 1000 for r in rs]
            # RepViT and TinyViT are within ~10% of each other: RepViT thick underneath, TinyViT thin dashed with open squares on top
            kw = {"repvit": dict(marker="o", ms=11, lw=5, zorder=2, alpha=0.9), "tinyvit": dict(marker="s", ms=7, lw=1.8, ls="--", zorder=3, mfc="white", mew=1.8)}.get(
                m, dict(marker="o", ms=6, lw=2, zorder=1))
            a.plot(ax_x, ax_y, color=color, label=label, **kw)
            if key == "per_image_ms":
                a.annotate(f"{ax_y[-1]:.1f}", (ax_x[-1], ax_y[-1]), textcoords="offset points", xytext=(9, {"tinyvit": 7, "repvit": -7}.get(m, 0)), fontsize=8, va="center", color=color)
    a.set_xlim(0, 17.5); a.set_ylim(bottom=0)                                    # linear axes
    a.set_xticks([1, 2, 4, 8, 16])
    a.set_xlabel("view count (frames per scene, N)"); a.set_ylabel(ylab); a.set_title(title, fontsize=10); a.grid(alpha=0.3)
ax[0].legend(fontsize=9)
fig.suptitle("CPU latency vs view count: ASE 700x700, 8 threads, fp32, depth-only head", fontsize=11)
fig.text(0.5, 0.005, "All models: scene 400 only (first N frames). RepViT: median of 3-5 repeats, channels_last; TinyViT / DA3-GIANT: one timed run. FastViT: not measured yet.", ha="center", fontsize=7.5, color="#555")
fig.tight_layout(rect=(0, 0.03, 1, 1))
out = ROOT / "deliverables/3_latency"
fig.savefig(out / "latency.png", dpi=150)
shutil.copy(ROOT / "results/compare/latency.csv", out / "latency.csv")
print("wrote", out / "latency.png")
