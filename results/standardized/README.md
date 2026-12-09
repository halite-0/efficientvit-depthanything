# Standardized stage-1 results (same data, loss, adapter and loop for every student)

Students trained with `train/` (DA3-GIANT teacher, 4-view windows of rectified 700x700 pinhole ASE frames) and scored with `evaluation/`. This is a different protocol from the older folders in `results/` (fisheye crop, 1 view, mixed training recipes), so don't mix the two tables.

```
standardized/
  accuracy_4views.csv      one row per model and comparison (mean over 200 images + 95% CI)
  latency_vs_views.csv     CPU latency for N = 1, 2, 4, 8, 16 views (scene 400)
  eval/<model>/
    per_image.csv          every image's AbsRel, RMSE, delta1 for the three comparisons
    summary.json           what was run: checkpoint, step, parameters, test set, metrics
    depthmaps/             700x700 depth maps, <scene>_<frame>.png (200 per model)
  eval/DA3-GIANT/depthmaps the teacher's maps, same naming
```
Models: `repvit_m2_3`, `tinyvit_21m`, `fastvit_sa24`, and `DA3-GIANT` (teacher).

## Protocol
- Test set: ASE scenes 400-409, the first 20 frames of each (200 images), 4 views per input (5 groups of 4 consecutive frames per scene), rectified to a 700x700 upright pinhole image (focal ~295.9 px).
- Ground truth: ASE depth on the same grid, converted from ray distance to z-depth, in meters. Invalid depth (0, 65535) and pixels outside the fisheye image are not scored.
- Per image: the prediction is median-scaled to the reference, then AbsRel, RMSE (m) and delta1 (< 1.25). Mean over the 200 images, 95% interval from 1000 scene resamples. Comparisons: `student_vs_gt`, `student_vs_teacher`, `teacher_vs_gt`.
- Depth maps: blue map (near = light, far = dark navy), range = 2nd-98th percentile of the frame's ground truth, prediction median-scaled to it, so the teacher's and every student's map of a frame share one scale. Gray = outside the fisheye image.

## Accuracy (4 views, 200 images)
| Model | AbsRel vs GT | RMSE vs GT (m) | delta1 vs GT | AbsRel vs teacher |
|---|---|---|---|---|
| FastViT-SA24 | 0.0467 | 0.201 | 0.974 | 0.0456 |
| TinyViT-21M | 0.0494 | 0.218 | 0.974 | 0.0483 |
| RepViT-M2.3 | 0.0528 | 0.204 | 0.975 | 0.0513 |
| DA3-GIANT (teacher) | 0.0063 | 0.063 | 0.998 | |

## Things to know
- **Latency is only comparable within one CPU.** RepViT's sweep ran on an AMD EPYC 9474F and FastViT's on an EPYC 9654 (8 threads, fp32, depth-only head in both). Each sweep timed DA3-GIANT on its own machine, so compare the `speedup_vs_teacher` column or the rows with the same `hardware`, not the raw milliseconds across models. **TinyViT's latency sweep is not in yet.**
- Checkpoints differ in which file was scored (see `checkpoint` and `step` in the accuracy CSV; RepViT is `final.pt`, FastViT's is at step 109,440).
- The older results (`results/<model>/`, `compare/`) are unchanged.
