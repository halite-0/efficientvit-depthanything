#!/usr/bin/env python3
"""Figures for one or more distillation runs (fisheye baseline, pinhole fine-tune, ...).

Reads what distill.py / evaluate.py / benchmark_cpu.py already write:
    <run>/log.jsonl                       training + validation curves
    <run>/<eval>/summary.json             aggregate metrics per view count
    <run>/<eval>/per_scene_v*.csv         per-scene metrics
    <run>/<eval>/per_view_v*.csv          per-image metrics       (evaluate.py, new)
    <run>/<eval>/preds_v1/*.npz           saved depth predictions (evaluate.py, new)
    results/benchmarks/{cpu,gpu}_benchmark.jsonl

    python scripts/distillation/plot_results.py \
        --run results/distill/tinyvit_da3giant/eval_test:fisheye \
        --run results/distill/tinyvit_pinhole/eval_test:pinhole \
        --out results/figures

Writes, per run: training_<label>.png, per_scene_<label>.png, depth_grid_<label>.png;
across runs: accuracy.png; and latency.png from the benchmark files.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TEACHER_C, STUDENT_C = "#8c8c8c", "#2b7bd6"
VIEW_C = {1: "#2b7bd6", 4: "#e07b28", 8: "#3a9e5c"}
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3, "font.size": 10})


# ----------------------------------------------------------------------------- io
def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def read_csv(path: Path):
    if not path.exists():
        return []
    with path.open() as f:
        return [{k: (v if k in ("member", "pred_file") else fnum(v)) for k, v in r.items()}
                for r in csv.DictReader(f)]


def by_scene(rows):
    """Average metrics over rows sharing a scene_id (per-frame eval has many rows per scene)."""
    groups = {}
    for r in rows:
        groups.setdefault(int(r["scene_id"]), []).append(r)
    out = []
    for sid, rs in groups.items():
        keys = {k for r in rs for k, v in r.items() if isinstance(v, float)}
        out.append({"scene_id": sid, **{k: float(np.nanmean([r.get(k, np.nan) for r in rs]))
                                         for k in keys if k != "scene_id"}})
    return out


def read_log(path: Path):
    train, val = [], []
    if not path.exists():
        return train, val
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        (val.append(d["val"]) if "val" in d else train.append(d))
    return train, val


def smooth(y, k=21):
    y = np.asarray(y, float)
    if len(y) < k:
        return y
    pad = k // 2
    yp = np.pad(y, pad, mode="edge")
    return np.convolve(yp, np.ones(k) / k, mode="valid")


class Run:
    def __init__(self, spec: str):
        path, _, label = spec.partition(":")
        self.eval_dir = Path(path)
        self.run_dir = self.eval_dir.parent
        self.label = label or self.run_dir.name
        self.summary = json.loads((self.eval_dir / "summary.json").read_text())
        self.views = sorted(int(v) for v in self.summary["by_views"])
        self.agg = {int(v): a for v, a in self.summary["by_views"].items()}
        self.scenes = {v: by_scene(read_csv(self.eval_dir / f"per_scene_v{v}.csv")) for v in self.views}
        self.per_view = {v: read_csv(self.eval_dir / f"per_view_v{v}.csv") for v in self.views}
        self.train, self.val = read_log(self.run_dir / "log.jsonl")


# ----------------------------------------------------------------------------- training
def plot_training(run: Run, out: Path):
    if not run.train:
        print(f"[{run.label}] no log.jsonl, skipping training curves")
        return
    st = np.array([r["step"] for r in run.train])
    fig, ax = plt.subplots(4, 1, figsize=(8, 11), sharex=True)
    fig.suptitle(f"Distillation, DA3-GIANT teacher to TinyViT student: {run.label}", fontweight="bold")

    for key, c in (("total", "#e07b28"), ("feat", "#2b7bd6"), ("depth", "#3a9e5c")):
        if key in run.train[0]:
            y = np.array([r[key] for r in run.train])
            ax[0].plot(st, y, color=c, alpha=0.2, lw=0.8)
            ax[0].plot(st, smooth(y), color=c, lw=1.6, label=key)
    ax[0].set_yscale("log")
    ax[0].set_title("training loss (total and main terms; light = raw, dark = smoothed)")
    ax[0].legend(loc="upper right", fontsize=8)

    g = np.array([r.get("grad_norm", np.nan) for r in run.train])
    ax[1].plot(st, g, color="#2b7bd6", alpha=0.25, lw=0.8)
    ax[1].plot(st, smooth(g), color="#2b7bd6", lw=1.6)
    ax[1].set_yscale("log")
    ax[1].set_title("gradient norm (before clipping)")

    if run.val:
        vs = [v["step"] for v in run.val]
        ax[2].plot(vs, [v.get("abs_rel", np.nan) for v in run.val], "o-", color="#2b7bd6", label="AbsRel")
        ax[2].plot(vs, [v.get("delta1", np.nan) for v in run.val], "o-", color="#e07b28", label="delta1")
        ax[2].set_ylim(0, 1.02)
        ax[2].legend(fontsize=8)
        best = min(run.val, key=lambda v: v.get("abs_rel", np.inf))
        ax[2].annotate(f"best {best['abs_rel']:.4f} @ {best['step']}", (best["step"], best["abs_rel"]),
                       textcoords="offset points", xytext=(0, 12), ha="center", fontsize=8)
        ax[3].plot(vs, [v.get("rot_err_deg", np.nan) for v in run.val], "o-", color="#8c8c8c")
    ax[2].set_title("depth agreement vs teacher (held-out val scenes)")
    ax[3].set_title("camera rotation error vs teacher, val (degrees)")
    ax[3].set_xlabel("step")
    fig.tight_layout()
    fig.savefig(out / f"training_{run.label}.png")
    plt.close(fig)


# ----------------------------------------------------------------------------- per scene
def plot_per_scene(run: Run, out: Path):
    v0 = run.views[0]
    base = [r for r in run.scenes[v0] if np.isfinite(r.get("s_vs_t_abs_rel", np.nan))]
    if not base:
        return
    order = sorted(base, key=lambda r: r["s_vs_t_abs_rel"])
    ids = [int(r["scene_id"]) for r in order]
    fig, ax = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1.4, 1]})

    x = np.arange(len(ids))
    ax[0].bar(x, [r["s_vs_t_abs_rel"] for r in order], color=VIEW_C.get(v0, STUDENT_C), alpha=0.45,
              label=f"{v0} view{'s' if v0 > 1 else ''} (bars)")
    for v in run.views[1:]:
        lut = {int(r["scene_id"]): r.get("s_vs_t_abs_rel", np.nan) for r in run.scenes[v]}
        ax[0].plot(x, [lut.get(i, np.nan) for i in ids], "o", color=VIEW_C.get(v, "k"), ms=4,
                   label=f"{v} views")
    ax[0].set_xticks(x, [str(i) for i in ids], rotation=90, fontsize=7)
    ax[0].set_xlabel("scene")
    ax[0].set_title("student vs teacher, AbsRel per test scene (lower is better)")
    ax[0].legend(fontsize=8)

    lim = [np.inf, 0]
    for v in run.views:
        t = np.array([r.get("teacher_vs_gt_abs_rel", np.nan) for r in run.scenes[v]])
        s = np.array([r.get("student_vs_gt_abs_rel", np.nan) for r in run.scenes[v]])
        ok = np.isfinite(t) & np.isfinite(s)
        if ok.any():
            ax[1].scatter(t[ok], s[ok], s=18, color=VIEW_C.get(v, "k"), alpha=0.8,
                          label=f"{v} view{'s' if v > 1 else ''}")
            lim = [min(lim[0], t[ok].min(), s[ok].min()), max(lim[1], t[ok].max(), s[ok].max())]
    if np.isfinite(lim[0]):
        pad = 0.05 * (lim[1] - lim[0] + 1e-6)
        lo, hi = max(0, lim[0] - pad), lim[1] + pad
        ax[1].plot([lo, hi], [lo, hi], "k--", lw=1, label="student = teacher")
        ax[1].set_xlim(lo, hi)
        ax[1].set_ylim(lo, hi)
    ax[1].set_xlabel("teacher AbsRel vs GT")
    ax[1].set_ylabel("student AbsRel vs GT")
    ax[1].set_title("vs ground truth, per scene (above the line = worse than teacher)")
    ax[1].legend(fontsize=8)
    fig.suptitle(f"{run.label}: per-scene results ({len(ids)} test scenes)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / f"per_scene_{run.label}.png")
    plt.close(fig)


# ----------------------------------------------------------------------------- accuracy
def plot_accuracy(runs: list[Run], out: Path):
    groups = [(r, v) for r in runs for v in r.views]
    names = [f"{r.label}\n{v} view{'s' if v > 1 else ''}" for r, v in groups]
    panels = [
        ("AbsRel, student vs teacher\n(lower is better)", [("student", "s_vs_t_abs_rel")]),
        ("AbsRel vs GT\n(per-image median scaling)", [("teacher", "teacher_vs_gt_pv_abs_rel"),
                                                       ("student", "student_vs_gt_pv_abs_rel")]),
        ("RMSE vs GT, m", [("teacher", "teacher_vs_gt_pv_rmse"), ("student", "student_vs_gt_pv_rmse")]),
        ("δ1 vs GT (higher is better)", [("teacher", "teacher_vs_gt_pv_delta1"),
                                              ("student", "student_vs_gt_pv_delta1")]),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(4.2 * 4, 4.6))
    x = np.arange(len(groups))
    for ax, (title, series) in zip(axes, panels):
        w = 0.8 / len(series)
        for j, (who, key) in enumerate(series):
            vals = [r.agg[v].get(key, np.nan) for r, v in groups]
            bars = ax.bar(x + (j - (len(series) - 1) / 2) * w, vals, w,
                          color=TEACHER_C if who == "teacher" else STUDENT_C,
                          label="DA3-GIANT" if who == "teacher" else "student")
            for b, val in zip(bars, vals):
                if np.isfinite(val):
                    ax.annotate(f"{val:.3f}", (b.get_x() + b.get_width() / 2, val), ha="center",
                                va="bottom", fontsize=7, xytext=(0, 2), textcoords="offset points")
        ax.set_xticks(x, names, fontsize=8)
        ax.set_title(title, fontsize=10)
        if "δ1" in title:
            ax.set_ylim(0, 1.08)
    axes[1].legend(fontsize=8)
    def size(r):
        a = r.agg[r.views[0]]
        s = f"{int(a.get('num_scenes', 0))} scenes"
        return s + (f", {int(a['num_images'])} images" if a.get("num_images") else "")
    fig.suptitle("Accuracy on held-out ASE test scenes (" +
                 "; ".join(f"{r.label}: {size(r)}" for r in runs) + ")", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "accuracy.png")
    plt.close(fig)


# ----------------------------------------------------------------------------- depth grid
def _scaled(pred, gt, m):
    return pred * (np.median(gt[m]) / np.median(pred[m])) if m.sum() > 10 else pred


def plot_depth_grid(run: Run, out: Path, views: int = 1):
    rows = [r for r in run.per_view.get(views, []) if np.isfinite(r.get("student_vs_gt_abs_rel", np.nan))]
    pdir = run.eval_dir / f"preds_v{views}"
    if not rows or not pdir.exists():
        print(f"[{run.label}] no per_view_v{views}.csv / preds_v{views}/ (re-run evaluate.py), skipping grid")
        return
    rows.sort(key=lambda r: r["student_vs_gt_abs_rel"])
    picks = [("5th percentile", 5), ("25th percentile", 25), ("median error", 50),
             ("75th percentile", 75), ("95th percentile", 95), ("highest error", 100)]
    chosen = []
    for name, q in picks:
        i = min(len(rows) - 1, int(round(q / 100 * (len(rows) - 1))))
        chosen.append((name, rows[i]))

    import matplotlib.colors as mcolors
    from depth_colors import DEPTH_CMAP as depth_cmap, ERROR_CMAP as err_cmap
    fig_h = 2.55 * len(chosen) + 0.8
    fig = plt.figure(figsize=(15.5, fig_h))
    gs = fig.add_gridspec(len(chosen), 9, width_ratios=[1, 1, 1, 1, 0.06, 0.32, 1, 1, 0.06],
                          wspace=0.08, hspace=0.12, top=1 - 0.75 / fig_h, bottom=0.02)
    titles = ["Image", "Ground truth", "DA3-GIANT", "Student", None, None, "DA3 error", "Student error"]
    for ri, (name, r) in enumerate(chosen):
        fname = r.get("pred_file") if isinstance(r.get("pred_file"), str) else f"scene_{int(r['scene_id']):05d}.npz"
        d = np.load(pdir / fname)
        v = int(r["view"])
        gt = d["gt"][v].astype(np.float32)
        m = np.isfinite(gt) & (gt > 0)
        t = _scaled(d["teacher"][v].astype(np.float32), gt, m)
        s = _scaled(d["student"][v].astype(np.float32), gt, m)
        lo, hi = np.percentile(gt[m], [2, 98]) if m.any() else (0, 1)
        norm = mcolors.Normalize(lo, hi, clip=False)
        mask = lambda a: np.ma.array(a, mask=~m)  # noqa: E731
        panels = [d["rgb"][v], mask(gt), mask(t), mask(s), None, None,
                  mask(np.abs(t - gt) / np.maximum(gt, 1e-6) * 100),
                  mask(np.abs(s - gt) / np.maximum(gt, 1e-6) * 100)]
        for ci, im in enumerate(panels):
            if im is None:
                continue
            ax = fig.add_subplot(gs[ri, ci])
            if ci == 0:
                ax.imshow(im)
                where = (f"frame {int(r['frame'])}" if np.isfinite(r.get("frame", np.nan)) else f"view {v}")
                ax.set_ylabel(f"{name}\nscene {int(r['scene_id'])}, {where}\n"
                              f"AbsRel: student {r['student_vs_gt_abs_rel']:.3f},\n"
                              f"DA3 {r.get('teacher_vs_gt_abs_rel', np.nan):.3f}", fontsize=8)
            elif ci <= 3:
                h_depth = ax.imshow(im, cmap=depth_cmap, norm=norm)
            else:
                h_err = ax.imshow(im, cmap=err_cmap, vmin=0, vmax=20)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
            if ri == 0:
                ax.set_title(titles[ci], fontsize=10)
        cb = fig.colorbar(h_depth, cax=fig.add_subplot(gs[ri, 4]), extend="both")
        cb.set_label("depth (m)", fontsize=8)
        cb.ax.tick_params(labelsize=7)
        cb = fig.colorbar(h_err, cax=fig.add_subplot(gs[ri, 8]), extend="max")
        cb.set_label("error (%)", fontsize=8)
        cb.ax.tick_params(labelsize=7)
    fig.suptitle(f"{run.label}: test depth, ordered by student AbsRel vs ground truth ({views}-view)\n"
                 "predictions median-scaled to GT per image; grey = no valid depth", fontsize=11)
    fig.savefig(out / f"depth_grid_{run.label}.png", bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------- latency
def plot_latency(paths: list[Path], out: Path):
    recs = []
    for p in paths:
        if p.exists():
            recs += [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    if not recs:
        print("no benchmark jsonl found, skipping latency")
        return
    latest = {}
    for r in recs:  # later lines override earlier ones for the same configuration
        key = (r.get("device", "cpu"), r["views"], r["res"], r.get("depth_only", False),
               r.get("amp", False), r["which"])
        latest[key] = r
    configs = sorted({k[:5] for k in latest})
    configs = [c for c in configs if (*c, "teacher") in latest and (*c, "student") in latest]
    if not configs:
        return
    fig, axes = plt.subplots(1, len(configs), figsize=(5.2 * len(configs), 3.4), squeeze=False)
    for ax, c in zip(axes[0], configs):
        dev, V, res, donly, amp = c
        t, s = latest[(*c, "teacher")], latest[(*c, "student")]
        for y, r in ((1, t), (0, s)):
            other = max(0.0, r["median_ms"] - r["backbone_ms"] - r["head_ms"])
            ax.barh(y, r["backbone_ms"], color="#6a4fd8", label="backbone" if y == 1 else None)
            ax.barh(y, r["head_ms"], left=r["backbone_ms"], color="#bdbdbd", label="head" if y == 1 else None)
            ax.barh(y, other, left=r["backbone_ms"] + r["head_ms"], color="#e6e6e6",
                    label="other" if y == 1 else None)
            ax.text(r["median_ms"] * 1.01, y, f"{r['median_ms']:,.0f} ms", va="center", fontsize=8)
        ax.set_yticks([0, 1], ["student", "DA3-GIANT"])
        ax.set_xlim(0, t["median_ms"] * 1.22)
        ax.set_xlabel("time per forward pass (ms)")
        dev_name = "GPU " + t.get("device_name", "") if dev == "gpu" else f"CPU, {t['threads']} threads"
        ax.set_title(f"{dev_name}\n{V} view{'s' if V > 1 else ''}, {res}×{res}"
                     f"{', depth-only head' if donly else ''}{', bf16' if amp else ''}: "
                     f"{t['median_ms'] / s['median_ms']:.1f}× overall, "
                     f"{t['backbone_ms'] / max(s['backbone_ms'], 1e-9):.0f}× backbone", fontsize=9)
        ax.grid(axis="y", visible=False)
    axes[0][0].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "latency.png")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="append", required=True, help="<eval dir>[:<label>], repeatable")
    p.add_argument("--bench", nargs="*", default=["results/benchmarks/cpu_benchmark.jsonl",
                                                  "results/benchmarks/gpu_benchmark.jsonl"])
    p.add_argument("--grid-views", type=int, default=1)
    p.add_argument("--out", default="results/figures")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = [Run(s) for s in a.run]
    for r in runs:
        plot_training(r, out)
        plot_per_scene(r, out)
        plot_depth_grid(r, out, a.grid_views)
    plot_accuracy(runs, out)
    plot_latency([Path(b) for b in a.bench], out)
    print(f"figures in {out}: " + ", ".join(sorted(f.name for f in out.glob("*.png"))))


if __name__ == "__main__":
    main()
