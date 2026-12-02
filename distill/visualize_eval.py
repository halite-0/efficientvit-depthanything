"""Figures for a stage-1 eval.

Summary plots from eval_test.json / latency.json (no model, no GPU; seconds):
  python -m distill.visualize_eval runs/stage1_s320                  # -> runs/stage1_s320/eval_summary.png
Qualitative grid (loads the checkpoint + teacher; use the GPU job run_visualize.sh):
  python -m distill.visualize_eval runs/stage1_s320 --qualitative    # -> runs/stage1_s320/eval_qualitative.png
Rows = test scenes ranked by student-vs-teacher AbsRel (best ... worst), one mid-scene frame each.
Columns = RGB | ground truth | teacher | student | relative error |student-teacher|/teacher.
Predictions are median-scaled to the ground truth for display only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def _load(p: Path):
    return json.load(open(p)) if p.exists() else None


def summary_plot(run: Path, out: Path, xrun: Path | None = None, tag: str = ""):
    ev = json.load(open(run / f"eval_test{tag}.json"))
    lat = _load(run / "latency.json")
    if xrun is None and (run.parent / (run.name + "_xview")).is_dir():
        xrun = run.parent / (run.name + "_xview")           # auto-detect the sibling cross-view run
    xv1 = _load(xrun / f"eval_test{tag}.json") if xrun else None          # cross-view student, 1 view
    xv4 = _load(xrun / f"eval_test_mv4{tag}.json") if xrun else None      # cross-view student, 4 views (4-view teacher)
    models = [("student", ev, "tab:blue"), ("cross-view, 1 view", xv1, "tab:green"), ("cross-view, 4 views", xv4, "tab:red")]
    models = [(n, e, c) for n, e, c in models if e is not None]
    ps = ev["per_scene"]
    scenes = sorted(ps, key=lambda s: ps[s]["vs_teacher"]["absrel"])
    fig, ax = plt.subplots(2, 2, figsize=(13, 10))

    a = ax[0, 0]
    a.bar(range(len(scenes)), [ps[s]["vs_teacher"]["absrel"] for s in scenes], color="tab:blue", alpha=0.5 if len(models) > 1 else 1,
          label="student (bars)")
    for n, e, c in models[1:]:
        a.plot(range(len(scenes)), [e["per_scene"].get(s, {}).get("vs_teacher", {}).get("absrel", np.nan) for s in scenes], "o", ms=4, color=c, label=n)
    a.set_xticks(range(len(scenes))); a.set_xticklabels(scenes, rotation=90, fontsize=7)
    a.set_title("model vs teacher, AbsRel per test scene (lower is better)", fontsize=11); a.set_xlabel("scene"); a.legend(fontsize=8)

    a = ax[0, 1]
    allv = []
    for n, e, c in models:
        sc = [s for s in scenes if s in e["per_scene"]]
        t = [e["per_scene"][s]["gt_teacher"]["absrel"] for s in sc]; st = [e["per_scene"][s]["gt_student"]["absrel"] for s in sc]
        a.scatter(t, st, s=18, color=c, label=n, alpha=0.8); allv += t + st
        if e is ev:
            for s, xx, yy in sorted(zip(sc, t, st), key=lambda r: r[2] - r[1])[-3:]:
                a.annotate(s, (xx, yy), fontsize=8)
    lim = [min(allv) * 0.95, max(allv) * 1.05]
    a.plot(lim, lim, "k--", lw=1, label="model = teacher")
    a.set_xlim(lim); a.set_ylim(lim); a.set_aspect("equal")
    a.set_title("vs ground truth, AbsRel per scene (above the line = worse than its teacher)", fontsize=11)
    a.set_xlabel("teacher"); a.set_ylabel("model"); a.legend(fontsize=8)

    a = ax[1, 0]
    cats = [("AbsRel\nvs teacher", "vs_teacher", "absrel"), ("AbsRel\nvs GT", "gt", "absrel"),
            ("delta1\nvs teacher", "vs_teacher", "delta1"), ("delta1\nvs GT", "gt", "delta1")]
    bars = [("teacher", "gray", lambda e, k, m: e["summary"]["gt_teacher"][m] if k == "gt" else None)] + [
        (n, c, (lambda e_: lambda _e, k, m: e_["summary"]["vs_teacher" if k == "vs_teacher" else "gt_student"][m])(e)) for n, e, c in models]
    if xv4 is not None:   # the 4-view teacher is a stronger reference than the single-view one
        bars.insert(1, ("teacher, 4 views", "#bdbdbd", lambda _e, k, m: xv4["summary"]["gt_teacher"][m] if k == "gt" else None))
    w = 0.8 / len(bars); xs = np.arange(len(cats))
    for i, (n, c, f) in enumerate(bars):
        vals = [f(ev, k, m) for _, k, m in cats]
        xp = [x + (i - (len(bars) - 1) / 2) * w for x in xs]
        a.bar([x for x, v in zip(xp, vals) if v is not None], [v for v in vals if v is not None], w, color=c, label=n)
        for x, v in zip(xp, vals):
            if v is not None:
                a.text(x, v, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    a.set_xticks(xs); a.set_xticklabels([c[0] for c in cats]); a.set_ylim(0, 1.1)
    a.set_title(f"overall, test scenes (baseline: {ev['n_images']} images, step {ev['ckpt_step']})", fontsize=11); a.legend(fontsize=8, ncol=2)

    a = ax[1, 1]
    if lat:
        sizes = list(lat["sizes"]); xs = np.arange(len(sizes)); w = 0.2
        series = [("teacher_backbone_ms", "teacher backbone"), ("student_backbone_ms", "student backbone"),
                  ("teacher_full_ms", "teacher full"), ("student_full_ms", "student full")]
        for i, (k, lab) in enumerate(series):
            vals = [lat["sizes"][s][k] for s in sizes]
            a.bar(xs + (i - 1.5) * w, vals, w, label=lab, color=["#9ecae1", "#3182bd", "#fdae6b", "#e6550d"][i])
        for i, s in enumerate(sizes):
            r = lat["sizes"][s]
            a.text(i - 0.5 * w, r["student_backbone_ms"], f"{r['backbone_speedup']:.0f}x", ha="center", va="bottom", fontsize=9)
            a.text(i + 1.5 * w, r["student_full_ms"], f"{r['full_speedup']:.1f}x", ha="center", va="bottom", fontsize=9)
        a.set_yscale("log"); a.set_xticks(xs); a.set_xticklabels(sizes)
        a.set_ylabel("ms (log)"); a.set_title(f"CPU latency (baseline student), batch 1, fp32, {lat['threads']} threads", fontsize=11); a.legend(fontsize=8)
    else:
        a.axis("off"); a.text(0.5, 0.5, "no latency.json", ha="center")
    fig.tight_layout(); fig.savefig(out, dpi=120)
    print(f"wrote {out} (models: {', '.join(n for n, _, _ in models)})")


def qualitative_plot(run: Path, out: Path, n: int, ckpt: Path | None, random_teacher: bool, size: str, device_arg: str):
    import sys
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from distill.data import IMAGENET_MEAN, IMAGENET_STD, list_frames
    from distill.eval_stage1 import DEPTH_ARGS, EvalSet, load_models, predict
    from distill.models import _Fp32Out

    ev = json.load(open(run / "eval_test.json"))
    split = json.load(open(ev["split_file"]))
    root = Path(split["root_hint"])
    ps = ev["per_scene"]
    ranked = sorted(ps, key=lambda s: ps[s]["vs_teacher"]["absrel"])
    picks = [ranked[int(round(q * (len(ranked) - 1)))] for q in np.linspace(0, 1, n)]
    frames = []
    for s in picks:
        fs = list_frames(root, 10, None, scenes=[s])
        frames.append(fs[len(fs) // 2])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device_arg == "auto" else torch.device(device_arg)
    amp = dict(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")
    a = argparse.Namespace(ckpt=ckpt or Path(ev["ckpt"]), random_teacher=random_teacher)
    net, student, _ = load_models(a, device)
    sbb = _Fp32Out(student)
    ds = EvalSet([[f] for f in frames], size)

    fig, axes = plt.subplots(n, 5, figsize=(17, 3.3 * n))
    for r, (s, f) in enumerate(zip(picks, frames)):
        x, gt, _ = ds[r]
        x5 = x[None].to(device)
        t = predict(net, net.backbone, x5, amp)[0, 0].cpu()
        st = predict(net, sbb, x5, amp)[0, 0].cpu()
        g = gt[0]
        valid = g > 0
        scale = lambda p: p * (g[valid].median() / p[valid].median())
        t, st = scale(t), scale(st)
        rgb = (x[0] * IMAGENET_STD + IMAGENET_MEAN).clamp(0, 1).permute(1, 2, 0).numpy()
        lo, hi = np.percentile(g[valid].numpy(), [2, 98])
        err = ((st - t).abs() / t.clamp(min=1e-6)).numpy()
        panels = [(rgb, None, "RGB"),
                  (np.where(valid, g, np.nan), (lo, hi), "ground truth"),
                  (t.numpy(), (lo, hi), "teacher"),
                  (st.numpy(), (lo, hi), "student"),
                  (err, (0, 0.3), "rel. error vs teacher")]
        for c, (img, rng, title) in enumerate(panels):
            ax = axes[r, c]
            if rng is None:
                ax.imshow(img)
            else:
                im = ax.imshow(img, cmap="magma" if c == 4 else "turbo_r", vmin=rng[0], vmax=rng[1])
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(title)
        axes[r, 0].set_ylabel(f"scene {s}\nAbsRel {ps[s]['vs_teacher']['absrel']:.3f}", fontsize=9)
    fig.suptitle("test scenes ranked by student-vs-teacher AbsRel (top = best, bottom = worst); depth in GT units, median-scaled to GT; "
                 "error clipped at 30%", fontsize=10)
    fig.tight_layout(); fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path, help="run dir with eval_test.json (and latency.json)")
    ap.add_argument("--xview-run", type=Path, default=None, help="cross-view run dir for the summary (default: <run>_xview if it exists)")
    ap.add_argument("--eval-tag", default="", help="suffix of the eval files, e.g. _first20s1 for eval_test_first20s1.json")
    ap.add_argument("--qualitative", action="store_true")
    ap.add_argument("--n", type=int, default=6, help="scenes in the qualitative grid")
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--size", default="max")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--random-teacher", action="store_true", help="tests only")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    if a.qualitative:
        qualitative_plot(a.run, a.out or a.run / "eval_qualitative.png", a.n, a.ckpt, a.random_teacher, a.size, a.device)
    else:
        summary_plot(a.run, a.out or a.run / f"eval_summary{a.eval_tag}.png", a.xview_run, a.eval_tag)
