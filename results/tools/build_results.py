"""Collect the per-model results of the 4-way comparison (RepViT, TinyViT, FastViT students + the DA3-GIANT teacher) into one layout and
build the comparison tables. Re-runnable; reads the other branches through git, so run it inside the repo.

  python results/tools/build_results.py import     # copy images + per-image metrics from the branches (tinyvit, fastvit, RepViT files)
  python results/tools/build_results.py compare    # results/compare/{summary.csv,summary.md,per_scene.csv,per_image.csv,metrics.png}

Layout (all models identical):
  results/inputs/scene400_frame00.png ...     the 200 700x700 RGB inputs (shared)       results/frames.csv   frame index -> ASE frame
  results/<model>/per_image.csv               model,scene_id,frame_idx,file,abs_rel,delta1,rmse   (vs ground truth)
  results/<model>/vis/<model>_scene400_frame00.png      colorized depth, median-scaled to GT
Protocol: ASE scenes 400-409, first 20 consecutive frames each (200 images), raw fisheye frame at 700x700, GT = raw ASE ray distance,
per-image median scaling, 1 view. Aggregates: mean over the 200 images (headline), median, and a 95% CI from resampling scenes.
"""
from __future__ import annotations

import csv
import json
import statistics as S
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "results"
HOME_REPO = Path.home() / "efficientvit-depthanything"          # where the RepViT run files live (untracked here)
MODELS = ["repvit", "tinyvit", "fastvit", "da3_giant"]
LABEL = {"repvit": "RepViT-M1.5", "tinyvit": "TinyViT", "fastvit": "FastViT-SA12", "da3_giant": "DA3-GIANT (teacher)"}
METRICS = ["abs_rel", "delta1", "rmse"]


def git_show(ref: str, path: str) -> bytes:
    return subprocess.run(["git", "-C", str(HOME_REPO), "show", f"{ref}:{path}"], check=True, capture_output=True).stdout


def git_ls(ref: str, prefix: str) -> list[str]:
    out = subprocess.run(["git", "-C", str(HOME_REPO), "ls-tree", "-r", "--name-only", ref, "--", prefix], check=True, capture_output=True, text=True).stdout
    return [l for l in out.splitlines() if l]


def write_per_image(model: str, rows: list[dict]):
    d = RES / model
    d.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda r: (int(r["scene_id"]), int(r["frame_idx"])))
    with open(d / "per_image.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["model", "scene_id", "frame_idx", "file", *METRICS])
        for r in rows:
            w.writerow([model, r["scene_id"], r["frame_idx"], f"scene{r['scene_id']}_frame{int(r['frame_idx']):02d}.png", *[f"{r[m]:.6f}" for m in METRICS]])
    print(f"  {model}: {len(rows)} rows -> {d / 'per_image.csv'}")


def copy_images(model: str, ref: str, src_dir: str, kind: str, rename):
    out = RES / model / kind
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in git_ls(ref, src_dir):
        name = rename(Path(p).name)
        if name:
            (out / name).write_bytes(git_show(ref, p)); n += 1
    print(f"  {model}/{kind}: {n} files")


def do_import():
    T, F = "origin/tinyvit", "origin/fastvit"
    P = "results/poster-eval"
    # shared inputs + frame manifest (TinyViT's export of the 200 inputs)
    (RES / "inputs").mkdir(parents=True, exist_ok=True)
    for p in git_ls(T, f"{P}/inputs"):
        (RES / "inputs" / Path(p).name).write_bytes(git_show(T, p))
    (RES / "frames.csv").write_bytes(git_show(T, f"{P}/frames.csv"))
    print("  inputs + frames.csv")

    # TinyViT student + DA3-GIANT teacher: compare/per_image.csv has both (vs_gt_*), keyed by file name
    rd = list(csv.DictReader(git_show(T, f"{P}/compare/per_image.csv").decode().splitlines()))
    for src, model in [("tinyvit", "tinyvit"), ("da3", "da3_giant")]:
        rows = [dict(scene_id=r["scene_id"], frame_idx=int(r["file"].split("frame")[1][:2]), abs_rel=float(r["vs_gt_abs_rel"]),
                     delta1=float(r["vs_gt_delta1"]), rmse=float(r["vs_gt_rmse"])) for r in rd if r["model"] == src]
        write_per_image(model, rows)
        copy_images(model, T, f"{P}/vis/{src}", "vis", lambda n, m=model, s=src: f"{m}_{n.split(s + '_', 1)[1]}" if n.startswith(src + "_") else None)

    # FastViT: the raw_fisheye setup (same protocol as the others); only colorized depth maps exist there
    rd = list(csv.DictReader(git_show(F, "400-409/raw_fisheye/per_image.csv").decode().splitlines()))
    write_per_image("fastvit", [dict(scene_id=r["scene_id"], frame_idx=int(r["frame_id"]), abs_rel=float(r["student_vs_gt_abs_rel"]),
                                     delta1=float(r["student_vs_gt_delta1"]), rmse=float(r["student_vs_gt_rmse"])) for r in rd])

    def fast_name(n):                       # scene400_f0000003_fastvit_sa12_student.png -> fastvit_scene400_frame03.png
        if not n.endswith("_student.png"):
            return None
        sc, fr = n.split("_")[0], int(n.split("_")[1][1:])
        return f"fastvit_{sc}_frame{fr:02d}.png"
    copy_images("fastvit", F, "400-409/raw_fisheye/depth_maps", "vis", fast_name)

    # RepViT: the per-frame CSV of the extra-set eval (rows pred=student, ref=gt, median aligned)
    f = HOME_REPO / "runs/stage1_s320/eval_extra_400-409_first20s1_per_frame.csv"
    rows = []
    for r in csv.DictReader(open(f)):
        if r["pred"] == "student" and r["ref"] == "gt":
            rows.append(dict(scene_id=r["scene"], frame_idx=int(r["frame"][-7:]), abs_rel=float(r["absrel"]), delta1=float(r["delta1"]), rmse=float(r["rmse"])))
    write_per_image("repvit", rows)
    vis = RES / "repvit" / "vis"
    print("  repvit images: not imported (export with distill/export_results.py on the RepViT branch, then copy its vis/ into results/repvit/vis)"
          if not vis.exists() else "  repvit images present")


# ------------------------------------------------------------------ compare --
def boot_ci(vals_by_scene: dict[str, list[float]], n=2000, seed=0):
    import random
    rng = random.Random(seed)
    ids = list(vals_by_scene)
    means = []
    for _ in range(n):
        pool = [v for i in (rng.choice(ids) for _ in ids) for v in vals_by_scene[i]]
        means.append(S.mean(pool))
    means.sort()
    return means[int(0.025 * n)], means[int(0.975 * n)]


def do_compare():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = RES / "compare"
    out.mkdir(exist_ok=True)
    allrows, summ, per_scene = [], {}, []
    for m in MODELS:
        p = RES / m / "per_image.csv"
        if not p.exists():
            print(f"  [skip] {m}: no per_image.csv"); continue
        rows = list(csv.DictReader(open(p)))
        allrows += rows
        s = dict(model=m, label=LABEL[m], n_images=len(rows), n_scenes=len({r["scene_id"] for r in rows}))
        for k in METRICS:
            vals = [float(r[k]) for r in rows]
            by_scene: dict[str, list[float]] = {}
            for r in rows:
                by_scene.setdefault(r["scene_id"], []).append(float(r[k]))
            lo, hi = boot_ci(by_scene)
            s.update({k: S.mean(vals), f"{k}_median": S.median(vals), f"{k}_ci95_lo": lo, f"{k}_ci95_hi": hi,
                      f"{k}_scene_mean": S.mean(S.mean(v) for v in by_scene.values())})
        summ[m] = s
        for sc in sorted({r["scene_id"] for r in rows}):
            rs = [r for r in rows if r["scene_id"] == sc]
            per_scene.append(dict(model=m, scene_id=sc, n=len(rs), **{k: S.mean(float(r[k]) for r in rs) for k in METRICS}))
    cols = ["model", "label", "n_images", "n_scenes"] + [f"{k}{suf}" for k in METRICS for suf in ("", "_median", "_ci95_lo", "_ci95_hi", "_scene_mean")]
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); [w.writerow({c: (f"{v[c]:.6f}" if isinstance(v[c], float) else v[c]) for c in cols}) for v in summ.values()]
    with open(out / "per_scene.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["model", "scene_id", "n", *METRICS]); [w.writerow([r["model"], r["scene_id"], r["n"], *[f"{r[k]:.6f}" for k in METRICS]]) for r in per_scene]
    with open(out / "per_image.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["model", "scene_id", "frame_idx", "file", *METRICS]); [w.writerow([r[c] for c in ["model", "scene_id", "frame_idx", "file", *METRICS]]) for r in allrows]
    md = ["# Accuracy vs ground truth: ASE scenes 400-409, first 20 frames each (200 images)", "",
          "Raw fisheye frames at 700x700, GT = raw ASE ray distance, per-image median scaling, 1 view. Mean over the 200 images; "
          "brackets = 95% CI from resampling the 10 scenes.", "",
          "| model | AbsRel ↓ | δ1 ↑ | RMSE (m) ↓ | AbsRel median |", "|---|---|---|---|---|"]
    for s in summ.values():
        md.append(f"| {s['label']} | {s['abs_rel']:.3f} [{s['abs_rel_ci95_lo']:.3f}, {s['abs_rel_ci95_hi']:.3f}] | "
                  f"{s['delta1']:.3f} [{s['delta1_ci95_lo']:.3f}, {s['delta1_ci95_hi']:.3f}] | "
                  f"{s['rmse']:.3f} [{s['rmse_ci95_lo']:.3f}, {s['rmse_ci95_hi']:.3f}] | {s['abs_rel_median']:.3f} |")
    (out / "summary.md").write_text("\n".join(md) + "\n")
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    ms = list(summ)
    for a, (k, t, better) in zip(ax, [("abs_rel", "AbsRel", "lower is better"), ("delta1", "δ1", "higher is better"), ("rmse", "RMSE (m)", "lower is better")]):
        v = [summ[m][k] for m in ms]
        err = [[summ[m][k] - summ[m][f"{k}_ci95_lo"] for m in ms], [summ[m][f"{k}_ci95_hi"] - summ[m][k] for m in ms]]
        a.bar(range(len(ms)), v, yerr=err, capsize=4, color=["#4C78A8", "#F58518", "#54A24B", "#9D9D9D"][: len(ms)])
        a.set_xticks(range(len(ms))); a.set_xticklabels([LABEL[m].split(" ")[0] for m in ms], fontsize=8, rotation=20)
        a.set_title(f"{t} ({better})", fontsize=10)
    fig.suptitle("ASE 400-409, 200 images, vs ground truth (mean, 95% CI over scenes)", fontsize=11)
    fig.tight_layout(); fig.savefig(out / "metrics.png", dpi=130)
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    {"import": do_import, "compare": do_compare}[sys.argv[1]]()
