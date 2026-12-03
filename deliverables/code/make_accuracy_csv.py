"""Deliverable 2: accuracy table. One row per model (DA3-GIANT, TinyViT, RepViT, FastViT), columns = AbsRel, delta1, RMSE.
Headline = mean over the 200 images (per-image median scaling to GT); the 95% CI (bootstrap over the 10 scenes) and the medians follow.
Source: results/compare/summary.csv (built by results/tools/build_results.py compare).   -> deliverables/2_accuracy/accuracy.csv
"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ORDER = [("da3_giant", "DA3-GIANT"), ("tinyvit", "TinyViT"), ("repvit", "RepViT"), ("fastvit", "FastViT")]
src = {r["model"]: r for r in csv.DictReader(open(ROOT / "results/compare/summary.csv"))}
cols = ["model", "abs_rel", "delta1", "rmse_m",
        "abs_rel_ci95_lo", "abs_rel_ci95_hi", "delta1_ci95_lo", "delta1_ci95_hi", "rmse_m_ci95_lo", "rmse_m_ci95_hi",
        "abs_rel_median", "delta1_median", "rmse_m_median", "n_images"]
out = ROOT / "deliverables/2_accuracy/accuracy.csv"
with open(out, "w", newline="") as f:
    w = csv.writer(f); w.writerow(cols)
    for key, label in ORDER:
        s = src[key]
        g = lambda k: f"{float(s[k]):.4f}"  # noqa: E731
        w.writerow([label, g("abs_rel"), g("delta1"), g("rmse"), g("abs_rel_ci95_lo"), g("abs_rel_ci95_hi"), g("delta1_ci95_lo"), g("delta1_ci95_hi"),
                    g("rmse_ci95_lo"), g("rmse_ci95_hi"), g("abs_rel_median"), g("delta1_median"), g("rmse_median"), s["n_images"]])
print(open(out).read())
