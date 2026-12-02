#!/usr/bin/env python3
"""Score any number of depth models on the same poster-eval frames and compare them.

Every model is a folder of depth maps, one per frame in frames.csv:
    <root>/depth/<model>/scene<id>_frame<NN>.png   uint16 PNG, millimetres, 0 = invalid
    (any positive scale is fine: predictions are median-scaled to GT per image here)
GT lives in <root>/depth/gt/. Folders are discovered automatically (everything under
<root>/depth except gt), or pass --model name=path for folders elsewhere (e.g. a friend's export).

Same protocol for every model, so numbers are directly comparable:
  * per-image median scaling to GT, valid = GT > 0 and prediction > 0
  * AbsRel, RMSE (m), delta1 (<1.25), also vs DA3 (fidelity) when depth/da3 exists
  * aggregate = mean over images, plus a 95% bootstrap CI that resamples SCENES (frames
    within a scene are correlated, so resampling images would overstate certainty)
  * paired comparison vs a reference model: mean per-image difference + CI, and win rate

    python scripts/distillation/compare_models.py --root results/poster-eval
    python scripts/distillation/compare_models.py --root results/poster-eval \
        --model fastvit=/path/to/fastvit_depth --model repvit=/path/to/repvit_depth --ref tinyvit

Writes <root>/compare/: per_image.csv, per_scene.csv, summary.csv, summary.md, abs_rel.png,
metrics.png (AbsRel / RMSE / delta1 panels).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

METRICS = ("abs_rel", "rmse", "delta1")
LOWER_BETTER = {"abs_rel": True, "rmse": True, "delta1": False}


def load_mm(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path), dtype=np.float32) / 1000.0


def score(pred: np.ndarray, gt: np.ndarray) -> dict:
    valid = np.isfinite(gt) & (gt > 0) & np.isfinite(pred) & (pred > 0)
    if valid.sum() < 10:
        return {m: np.nan for m in METRICS}
    p = pred * (np.median(gt[valid]) / np.median(pred[valid]))
    p, t = p[valid], gt[valid]
    ratio = np.maximum(p / t, t / p)
    return {"abs_rel": float(np.mean(np.abs(p - t) / t)),
            "rmse": float(np.sqrt(np.mean((p - t) ** 2))),
            "delta1": float(np.mean(ratio < 1.25))}


def scene_bootstrap(values: np.ndarray, scenes: np.ndarray, n: int = 2000, seed: int = 0):
    """95% CI of the image mean, resampling whole scenes with replacement."""
    ok = np.isfinite(values)
    values, scenes = values[ok], scenes[ok]
    uniq = np.unique(scenes)
    if len(uniq) < 2:
        return np.nan, np.nan
    groups = [values[scenes == s] for s in uniq]
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n):
        pick = rng.integers(0, len(groups), len(groups))
        means.append(np.concatenate([groups[int(i)] for i in pick]).mean())
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="results/poster-eval")
    p.add_argument("--model", action="append", default=[], help="name=folder (extra/external models)")
    p.add_argument("--ref", default="", help="reference model for paired comparisons (default: first student)")
    p.add_argument("--latency", default="", help="optional CSV: model,ms_per_image[,device] to add to the table")
    a = p.parse_args()
    root = Path(a.root)
    gt_dir = root / "depth" / "gt"
    frames = list(csv.DictReader(open(root / "frames.csv")))
    files = [f["file"] for f in frames]
    scene_of = {f["file"]: int(f["scene_id"]) for f in frames}

    models = {d.name: d for d in sorted((root / "depth").iterdir()) if d.is_dir() and d.name != "gt"}
    for spec in a.model:
        name, _, path = spec.partition("=")
        models[name] = Path(path)
    order = ["da3"] + [m for m in models if m != "da3"] if "da3" in models else list(models)
    for name in order:  # every model must cover every frame at GT resolution
        missing = [f for f in files if not (models[name] / f).exists()]
        if missing:
            raise SystemExit(f"{name}: {len(missing)} of {len(files)} frames missing, e.g. {missing[:3]}")
    print(f"{len(files)} frames, {len(set(scene_of.values()))} scenes; models: {', '.join(order)}")

    rows = []
    for f in files:
        gt = load_mm(gt_dir / f)
        da3 = load_mm(models["da3"] / f) if "da3" in models else None
        for name in order:
            pred = load_mm(models[name] / f)
            if pred.shape != gt.shape:
                raise SystemExit(f"{name}/{f}: shape {pred.shape} != GT {gt.shape} (must be pixel-aligned)")
            r = {"model": name, "scene_id": scene_of[f], "file": f,
                 **{f"vs_gt_{k}": v for k, v in score(pred, gt).items()}}
            if da3 is not None and name != "da3":
                r.update({f"vs_da3_{k}": v for k, v in score(pred, da3).items()})
            rows.append(r)

    out = root / "compare"
    out.mkdir(exist_ok=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("model", "scene_id", "file"), k))
    with open(out / "per_image.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    def col(name, key):
        rs = [r for r in rows if r["model"] == name]
        return (np.array([r.get(key, np.nan) for r in rs], float),
                np.array([r["scene_id"] for r in rs]))

    latency = {}
    if a.latency and Path(a.latency).exists():
        latency = {r["model"]: float(r["ms_per_image"]) for r in csv.DictReader(open(a.latency))}
    for js in (root / "metrics").glob("*_summary.json"):  # poster_eval.py timings
        d = json.loads(js.read_text())
        latency.setdefault(d["model"], d["metrics"].get("student_ms", np.nan))
        latency.setdefault("da3", d["metrics"].get("teacher_ms", np.nan))

    summary, per_scene = [], []
    for name in order:
        s = {"model": name, "n_images": int(np.isfinite(col(name, "vs_gt_abs_rel")[0]).sum())}
        for pre in ("vs_gt", "vs_da3"):
            for m in METRICS:
                v, sc = col(name, f"{pre}_{m}")
                if not np.isfinite(v).any():
                    continue
                lo, hi = scene_bootstrap(v, sc)
                s[f"{pre}_{m}"] = float(np.nanmean(v))
                s[f"{pre}_{m}_median"] = float(np.nanmedian(v))
                s[f"{pre}_{m}_ci95"] = f"[{lo:.4f}, {hi:.4f}]"
        if name in latency:
            s["ms_per_image"] = latency[name]
        summary.append(s)
        v, sc = col(name, "vs_gt_abs_rel")
        for sid in sorted(set(sc)):
            per_scene.append({"model": name, "scene_id": int(sid),
                              "vs_gt_abs_rel": float(np.nanmean(v[sc == sid])),
                              "n": int((sc == sid).sum())})

    ref = a.ref or next((m for m in order if m != "da3"), order[0])
    rv, rsc = col(ref, "vs_gt_abs_rel")
    for s in summary:
        if s["model"] == ref:
            continue
        v, sc = col(s["model"], "vs_gt_abs_rel")
        d = v - rv
        lo, hi = scene_bootstrap(d, sc)
        s[f"dAbsRel_vs_{ref}"] = float(np.nanmean(d))
        s[f"dAbsRel_vs_{ref}_ci95"] = f"[{lo:.4f}, {hi:.4f}]"
        s[f"win_rate_vs_{ref}"] = float(np.nanmean(v < rv))

    sk = sorted({k for s in summary for k in s}, key=lambda k: (k != "model", k))
    with open(out / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=sk)
        w.writeheader()
        w.writerows(summary)
    with open(out / "per_scene.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_scene[0]))
        w.writeheader()
        w.writerows(per_scene)

    f3 = lambda x: f"{x:.4f}" if isinstance(x, float) and np.isfinite(x) else "-"  # noqa: E731
    lines = [f"# Model comparison: {len(files)} frames, {len(set(scene_of.values()))} scenes", "",
             "Per-image median scaling; mean over images; 95% CI resamples scenes.", "",
             "| model | AbsRel vs GT ↓ | 95% CI | RMSE (m) ↓ | δ1 ↑ | AbsRel vs DA3 ↓ | "
             f"ΔAbsRel vs {ref} | win rate vs {ref} | ms / image |",
             "|---|---|---|---|---|---|---|---|---|"]
    for s in summary:
        lines.append(f"| {s['model']} | {f3(s.get('vs_gt_abs_rel'))} | {s.get('vs_gt_abs_rel_ci95', '-')} | "
                     f"{f3(s.get('vs_gt_rmse'))} | {f3(s.get('vs_gt_delta1'))} | {f3(s.get('vs_da3_abs_rel'))} | "
                     f"{f3(s.get(f'dAbsRel_vs_{ref}'))} | {f3(s.get(f'win_rate_vs_{ref}'))} | "
                     f"{f3(s.get('ms_per_image')) if 'ms_per_image' in s else '-'} |")
    lines += ["", f"ΔAbsRel < 0 = better than {ref}; win rate = share of images where the model's "
              f"AbsRel is lower than {ref}'s. Latency only comparable on the same hardware and settings."]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(1.6 + 1.3 * len(summary), 3.6))
        xs = np.arange(len(summary))
        means = [s.get("vs_gt_abs_rel", np.nan) for s in summary]
        cis = [s.get("vs_gt_abs_rel_ci95", "[nan, nan]").strip("[]").split(",") for s in summary]
        lo = [m - float(c[0]) for m, c in zip(means, cis)]
        hi = [float(c[1]) - m for m, c in zip(means, cis)]
        ax.bar(xs, means, yerr=[lo, hi], capsize=4,
               color=["#8c8c8c" if s["model"] == "da3" else "#2b7bd6" for s in summary])
        for x, m in zip(xs, means):
            ax.annotate(f"{m:.4f}", (x, m), ha="center", va="bottom", xytext=(0, 3),
                        textcoords="offset points", fontsize=8)
        ax.set_xticks(xs, [s["model"] for s in summary])
        ax.set_ylabel("AbsRel vs GT (lower is better)")
        ax.set_title(f"{len(files)} held-out frames, 95% CI over scenes", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(out / "abs_rel.png", dpi=150)

        # AbsRel / RMSE / delta1 side by side, same model order and colours
        labels = {"abs_rel": "AbsRel ↓", "rmse": "RMSE (m) ↓", "delta1": "δ1 (<1.25) ↑"}
        colors = ["#8c8c8c" if s["model"] == "da3" else "#2b7bd6" for s in summary]
        fig, axes = plt.subplots(1, len(METRICS), figsize=(1.2 + 3.4 * len(METRICS), 3.6))
        for ax, m in zip(axes, METRICS):
            means = [s.get(f"vs_gt_{m}", np.nan) for s in summary]
            cis = [s.get(f"vs_gt_{m}_ci95", "[nan, nan]").strip("[]").split(",") for s in summary]
            err = [[v - float(c[0]) for v, c in zip(means, cis)], [float(c[1]) - v for v, c in zip(means, cis)]]
            ax.bar(xs, means, yerr=err, capsize=4, color=colors)
            for x, v in zip(xs, means):
                ax.annotate(f"{v:.3f}", (x, 0), ha="center", va="bottom", xytext=(0, 6),
                            textcoords="offset points", fontsize=9, color="white", fontweight="bold")
            ax.set_xticks(xs, [s["model"] for s in summary])
            ax.set_title(labels[m], fontsize=10)
            if m == "delta1":
                ax.set_ylim(0, 1)
            ax.spines[["top", "right"]].set_visible(False)
        fig.suptitle(f"{len(files)} held-out frames vs GT, mean over images, 95% CI over scenes", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / "metrics.png", dpi=150)
    except ImportError:
        pass
    print(f"\nWrote {out}/")


if __name__ == "__main__":
    main()
