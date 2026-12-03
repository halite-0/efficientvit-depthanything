"""Deliverable 3: CPU latency vs view count (views mode: one scene with N views per forward pass, 700x700, fp32, 8 threads, depth-only head).
Left: seconds per image; right: seconds for the whole N-view forward pass. One shared legend on the right; the N=16 values are labelled on the plots.
DA3-GIANT, TinyViT, RepViT (FastViT is added when its sweep exists).
Source: results/compare/latency.csv (built by results/tools/build_results.py latency).   -> deliverables/3_latency/latency.png + latency.csv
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
STYLE = {"da3_giant": ("DA3-GIANT (teacher)", "#7f7f7f"), "tinyvit": ("TinyViT", "#F58518"), "repvit": ("RepViT", "#4C78A8"), "fastvit": ("FastViT", "#54A24B")}
# RepViT and TinyViT are within ~10% of each other: RepViT thick underneath, TinyViT thin solid on top
KW = {"repvit": dict(marker="o", ms=16, lw=7, zorder=2, alpha=0.9), "tinyvit": dict(marker="s", ms=9, lw=3, zorder=3),
      "da3_giant": dict(marker="o", ms=10, lw=3.5, zorder=1), "fastvit": dict(marker="o", ms=10, lw=3.5, zorder=1)}
rows = list(csv.DictReader(open(ROOT / "results/compare/latency.csv")))
last = {}                                                                # (panel key, model) -> value in seconds at the largest N
fig, ax = plt.subplots(1, 2, figsize=(17.5, 6.6))
PANELS = [(ax[0], "per_image_ms", "latency per image (s)", "per image"), (ax[1], "forward_ms", "latency per forward pass (s)", "whole N-view pass")]
for a, key, ylab, title in PANELS:
    for m, (label, color) in STYLE.items():
        rs = sorted((r for r in rows if r["model"] == m), key=lambda r: int(r["n_views"]))
        if rs:
            xs, ys = [int(r["n_views"]) for r in rs], [float(r[key]) / 1000 for r in rs]
            a.plot(xs, ys, color=color, label=label, **KW[m])
            last[(key, m)] = (xs[-1], ys[-1])
    a.set_xticks([1, 2, 4, 8, 16]); a.set_xlim(0, 17)
    a.set_xlabel("view count N (frames per scene)"); a.set_ylabel(ylab); a.set_title(title, fontsize=22, fontweight="bold"); a.grid(alpha=0.3)


def label(a, key, models, text, color):
    pts = [last[(key, m)] for m in models if (key, m) in last]
    if pts:
        x, y = pts[0][0], max(p[1] for p in pts)
        a.annotate(text, (x, y), textcoords="offset points", xytext=(16, 16), ha="right", va="bottom", fontsize=19, fontweight="bold", color=color)


def rng(key, models, unit="s"):                                          # "1.6-1.7 s" (or a single value when they round the same)
    v = [last[(key, m)][1] for m in models if (key, m) in last]
    lo, hi = min(v), max(v)
    fmt = (lambda t: f"{t:.1f}") if key == "per_image_ms" else (lambda t: f"{t:.0f}")
    return f"{fmt(lo)} {unit}" if fmt(lo) == fmt(hi) else f"{fmt(lo)}–{fmt(hi)} {unit}"


for a, key, _, _ in PANELS:
    label(a, key, ["da3_giant"], rng(key, ["da3_giant"]), STYLE["da3_giant"][1])
    label(a, key, ["tinyvit", "repvit"], rng(key, ["tinyvit", "repvit"]), "#333333")
    top = max(v[1] for (k, _), v in last.items() if k == key)
    a.set_ylim(0, top * 1.22)                                            # room for the labels above the points
handles, labels = ax[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="center right", bbox_to_anchor=(0.995, 0.5), frameon=True, handlelength=2.2)
fig.suptitle("CPU latency vs view count (700x700, 8 threads, fp32, depth-only head)", fontsize=24, fontweight="bold", x=0.45)
fig.text(0.45, 0.005, "All models: scene 400 only (first N frames). RepViT: median of 3-5 repeats, channels_last; TinyViT / DA3-GIANT: one timed run. FastViT: not measured yet.",
         ha="center", fontsize=13, color="#444")
fig.tight_layout(rect=(0, 0.04, 0.82, 1))
out = ROOT / "deliverables/3_latency"
fig.savefig(out / "latency.png", dpi=140)
shutil.copy(ROOT / "results/compare/latency.csv", out / "latency.csv")
print("wrote", out / "latency.png")
