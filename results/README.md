# Results: DA3 distillation, 4-way comparison (RepViT, TinyViT, FastViT students + DA3-GIANT teacher)

**Newer results (standardized training and evaluation, 4 views, rectified pinhole input) are in [`standardized/`](standardized/README.md); the folders below are the older fisheye, 1-view comparison.**

One folder per model, identical layout. Everything is rebuilt by `results/tools/build_results.py` (`import`, then `compare`).

```
results/
  inputs/            the 200 700x700 RGB inputs (shared)         frames.csv: frame index -> ASE frame file
  <model>/           repvit | tinyvit | fastvit | da3_giant
    per_image.csv    model, scene_id, frame_idx, file, abs_rel, delta1, rmse   (vs ground truth, 200 rows)
    vis/             colorized depth, <model>_scene400_frame00.png
  compare/           summary.csv/.md (mean, median, 95% CI), per_scene.csv, per_image.csv, metrics.png
```

## Protocol (the same for every model)
- ASE scenes 400-409, the **first 20 consecutive frames** of each scene = **200 images**, each run alone (1 view).
- Raw fisheye frames at 700x700 (not undistorted), ground truth = raw ASE depth (ray distance, uint16 mm; 0 and 65535 invalid).
- Per-image median scaling of the prediction to GT, then AbsRel (mean over pixels of |p-g|/g), δ1 (max(p/g,g/p) < 1.25) and RMSE (m).
- Headline = **mean over the 200 images**; the median and a 95% CI (bootstrap resampling the 10 scenes, 2000 draws, seed 0) are in `compare/`.

## Known differences / gaps
- TODO: the RepViT student was distilled from DA3-LARGE, the others from DA3-GIANT. Treated as the same for now (to be corrected later); student-vs-teacher numbers are not in the shared files.
- 704 -> 700: RepViT and FastViT center-crop, TinyViT resizes (DA3's own preprocessing). Tiny effect; DA3-GIANT's numbers are TinyViT's run.
- FastViT's headline numbers (undistorted, z-depth GT, AbsRel 0.03) are **not** in this folder; only its `raw_fisheye/` setup matches this protocol.
- Images are colorized depth only (`vis/`); raw uint16 depth is not included.
- Latency (`<model>/latency_cpu.csv`, `compare/latency.{csv,md,png}`) is **views mode** only: one scene with N = 1,2,4,8,16 views per forward pass, 700x700, fp32, 8 threads, depth-only head, forward time only (loading/preprocessing excluded). all models use scene 400 only (the first N frames): TinyViT and DA3-GIANT are a single timed run, RepViT the median of 3-5 repeats ( student in channels_last, monocular so its views are processed independently). **FastViT is missing** until its sweep is pushed.
