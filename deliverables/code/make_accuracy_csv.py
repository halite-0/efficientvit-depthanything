"""Deliverable 2: accuracy table. results/accuracy_4views.csv -> deliverables/2_accuracy/accuracy.csv

One row per model: AbsRel, RMSE (m) and delta1 against ground truth (mean over the 200 test images, with the 95% interval from resampling the
10 scenes), plus AbsRel and delta1 against the DA3-GIANT teacher. 4 views per input, rectified 700x700 pinhole (see results/README.md).

  python deliverables/code/make_accuracy_csv.py
"""
import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NAMES = {"DA3-GIANT": "DA3-GIANT (teacher)", "tinyvit_21m": "TinyViT", "repvit_m2_3": "RepViT", "fastvit_sa24": "FastViT", "efficientvit_b2": "EfficientViT"}
ORDER = list(NAMES)
ap = argparse.ArgumentParser()
ap.add_argument("--exclude", nargs="+", default=[], metavar="MODEL", help="leave these models out, by their name in the CSV, e.g. efficientvit_b2")
ap.add_argument("--out-dir", type=Path, default=ROOT / "deliverables/2_accuracy")
args = ap.parse_args()
ORDER = [m for m in ORDER if m not in args.exclude]
rows = list(csv.DictReader(open(ROOT / "results/accuracy_4views.csv")))
by = {(r["model"], r["comparison"]): r for r in rows}
cols = ["model", "n_images"]
for m in ("absrel", "rmse_m", "delta1"):
    cols += [f"{m}_vs_gt", f"{m}_vs_gt_ci95_low", f"{m}_vs_gt_ci95_high"]
cols += ["absrel_vs_teacher", "delta1_vs_teacher", "params_total_m", "checkpoint_step"]
out = []
for model in ORDER:
    gt = by.get((model, "student_vs_gt")) or by.get((model, "teacher_vs_gt"))
    if gt is None:
        continue
    te = by.get((model, "student_vs_teacher"))
    row = {"model": NAMES[model], "n_images": gt["n_images"], "params_total_m": gt.get("params_total_m", ""), "checkpoint_step": gt.get("step", "")}
    for src, dst in (("absrel", "absrel"), ("rmse", "rmse_m"), ("delta1", "delta1")):
        row[f"{dst}_vs_gt"] = gt[src]
        row[f"{dst}_vs_gt_ci95_low"], row[f"{dst}_vs_gt_ci95_high"] = gt[f"{src}_ci95_low"], gt[f"{src}_ci95_high"]
    row["absrel_vs_teacher"], row["delta1_vs_teacher"] = (te["absrel"], te["delta1"]) if te else ("", "")
    out.append(row)
dest = args.out_dir
dest.mkdir(parents=True, exist_ok=True)
with open(dest / "accuracy.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(out)
print("wrote", dest / "accuracy.csv")
