# Results: standardized stage-1 students (RepViT, TinyViT, FastViT, EfficientViT) vs the DA3-GIANT teacher

Students trained with `train/` (same data, loss, adapter and loop; DA3-GIANT teacher; 4-view windows of rectified 700x700 pinhole ASE frames) and scored with `evaluation/`. The older fisheye / 1-view comparison is not in git any more (kept locally in the ignored `archive/`).

```
results/
  accuracy_4views.csv      one row per model and comparison (mean over 200 images + 95% CI)
  latency_vs_views.csv     CPU latency for N = 1, 2, 4, 8, 16 views (scene 400); timed_with = which job a row came from
  inputs/                  the 200 rectified 700x700 test images, <scene>_<frame>.jpg
  gt/depthmaps/            ground-truth depth, same colormap and range as the predictions
  gt/depth_range.csv       per-frame color range in meters (lo_m, hi_m = ground truth 2nd-98th percentile), for the grids' depth scales
  da3_giant/depthmaps/     the teacher's depth maps
  repvit/  tinyvit/  fastvit/  efficientvit/
    per_image.csv          every image's AbsRel, RMSE, delta1 for student_vs_gt / student_vs_teacher / teacher_vs_gt
    summary.json           what was run: checkpoint, step, parameters, test set, metrics
    depthmaps/             the student's 200 depth maps
  tools/make_inputs_and_gt.py   rebuilds inputs/ and gt/ (run from the RepViT or main branch: needs train/ and evaluation/)
```
Depth maps are `<scene>_<frame>.png`, 700x700. Figures built from these are in `../deliverables/`.

## Protocol
- Test set: ASE scenes 400-409, the first 20 frames of each (200 images), 4 views per input (5 groups of 4 consecutive frames per scene), rectified to a 700x700 upright pinhole image (focal ~295.9 px).
- Ground truth: ASE depth on the same grid, converted from ray distance to z-depth, in meters. Invalid depth (0, 65535) and pixels outside the fisheye image are not scored.
- Per image: the prediction is median-scaled to the reference, then AbsRel, RMSE (m) and delta1 (< 1.25). Mean over the 200 images, 95% interval from 1000 scene resamples.
- Depth maps: blue map (near = light, far = dark navy), range = 2nd-98th percentile of the frame's ground truth, prediction median-scaled to it, so the teacher's and every student's map of a frame share one scale. Gray = outside the fisheye image.

## Accuracy (4 views, 200 images)
| Model | AbsRel vs GT | RMSE vs GT (m) | delta1 vs GT | AbsRel vs teacher |
|---|---|---|---|---|
| FastViT-SA24 | 0.0467 | 0.201 | 0.974 | 0.0456 |
| TinyViT-21M | 0.0494 | 0.218 | 0.974 | 0.0483 |
| RepViT-M2.3 | 0.0528 | 0.204 | 0.975 | 0.0513 |
| EfficientViT-B2 | 0.0698 | 0.262 | 0.956 | 0.0684 |
| DA3-GIANT (teacher) | 0.0063 | 0.063 | 0.998 | |

## Model sizes (parameters, millions)
Each student is a trunk plus the shared cross-view adapter; together they replace DA3's backbone. Counts are from the scored checkpoints (`params_*_m` in `accuracy_4views.csv`; RepViT fused for inference).

| Model | Trunk | Adapter | Student total | Trunk input |
|---|---|---|---|---|
| FastViT-SA24 | 20.33 | 8.81 | 29.14 | 700 px |
| TinyViT-21M | 20.68 | 8.88 | 29.56 | 512 px (resized inside the trunk) |
| RepViT-M2.3 | 22.29 | 8.87 | 31.15 | 700 px |
| EfficientViT-B2 | 14.98 | 8.75 | 23.72 | 700 px |

## Things to know
- **Latency was timed on two kinds of CPU.** RepViT's and EfficientViT's jobs ran on an AMD EPYC 9474F, FastViT's and TinyViT's on an EPYC 9654 (8 threads, fp32, depth-only head). Each job also timed DA3-GIANT, and that teacher is about 2x slower on the 9654 at 4+ views (e.g. 46 s vs 24 s per image at N = 16, the same in both 9654 jobs). Compare each student with the teacher from its own job (`timed_with`, `speedup_vs_teacher`), not raw milliseconds across the two CPU groups; RepViT and EfficientViT can be compared directly. The latency figure draws one DA3-GIANT line, the one timed in FastViT's job (it rises steadily with N, whereas the runs on the 9474F dip at N = 4), so the RepViT and EfficientViT lines (9474F) are compared against a teacher timed on the slower CPU, which makes their speedup look larger than it is.
- Checkpoints differ in which file was scored (see `checkpoint` and `step` in the accuracy CSV; RepViT is `final.pt`, FastViT is at step 109,440).
