"""Plot stage-1 training curves from <run>/log.jsonl.

  python -m distill.plot_loss runs/stage1            # writes runs/stage1/loss.png
  python -m distill.plot_loss runs/stage1 --smooth 50 --out loss.png

Resumed/crashed runs can log the same step twice; the latest entry per step wins.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def load(path: Path):
    rows, depth, held_out = {}, {}, False
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        if "depth_sanity" in d:
            depth[d["step"]] = d["depth_sanity"]
            held_out = d.get("held_out", False)
        elif "loss" in d:
            rows[d["step"]] = d
    return [rows[k] for k in sorted(rows)], [(k, depth[k]) for k in sorted(depth)], held_out


def smooth(ys, w):
    if w <= 1:
        return ys
    out, acc = [], 0.0
    for i, y in enumerate(ys):
        acc += y
        if i >= w:
            acc -= ys[i - w]
        out.append(acc / min(i + 1, w))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path, help="run dir containing log.jsonl")
    ap.add_argument("--out", type=Path, default=None, help="default: <run>/loss.png")
    ap.add_argument("--smooth", type=int, default=20, help="moving-average window in logged points")
    a = ap.parse_args()

    rows, depth, held_out = load(a.run / "log.jsonl")
    steps = [r["step"] for r in rows]
    panels = [("loss", "training loss: feature MSE vs teacher (patch + camera token, summed over 4 layers)", True),
              ("L3/cos", "last-layer patch features: cosine similarity, student vs teacher (1 = identical)", False),
              ("grad_norm", "gradient norm (before clipping)", True)]
    if depth:
        panels.append(("depth", "depth agreement vs teacher (%s)" % ("held-out val scenes" if held_out else "train imgs"), False))

    fig, axes = plt.subplots(len(panels), 1, figsize=(9, 3 * len(panels)), sharex=True)
    for ax, (key, title, log) in zip(axes, panels):
        if key == "depth":
            ax.plot([s for s, _ in depth], [d["absrel"] for _, d in depth], "o-", label="AbsRel")
            ax.plot([s for s, _ in depth], [d["delta1"] for _, d in depth], "o-", label="delta1")
            ax.legend()
        else:
            ys = [r[key] for r in rows]
            ax.plot(steps, ys, alpha=0.25, lw=0.8)
            ax.plot(steps, smooth(ys, a.smooth), lw=1.5)
            if log:
                ax.set_yscale("log")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("step")
    fig.suptitle(f"Stage-1 distillation, DA3-LARGE teacher to RepViT student: {a.run.name}", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = a.out or a.run / "loss.png"
    fig.savefig(out, dpi=120)
    print(f"wrote {out} ({len(rows)} points, steps {steps[0]}-{steps[-1]})")


if __name__ == "__main__":
    main()
