# Deliverables

Built from `results/` (protocol and caveats in `results/README.md`), which lives on the `results-consolidation` branch, not on `main`; the scripts need that folder next to `deliverables/` to rerun. Rebuild from the repo root:

```bash
python deliverables/code/make_accuracy_csv.py      # 2_accuracy/accuracy.csv
python deliverables/code/make_latency_plot.py      # 3_latency/latency.png
python deliverables/code/make_grids.py --tile 192 --transpose --name all_images_grid \
    --select $(for s in $(seq 400 409); do for f in $(seq 0 19); do echo -n "$s:$f "; done; done)   # 1_grids: all 200 images
python deliverables/code/make_grids.py --select 400:11 401:0 403:14 404:15 405:0 406:16 407:0 --tile 420 --transpose --name selected_grid_transposed
python deliverables/code/make_grids.py --select 400:11 401:0 403:14 404:15 405:0 406:16 407:0 --tile 420 --name selected_grid
```
(needs `matplotlib` and `Pillow`.)

| Folder | What |
|---|---|
| `1_grids/all_images_grid.png` | All 200 test images, one row each: (scene, frame) label, then columns Image, Ground truth, DA3-GIANT, TinyViT, RepViT, FastViT. Depth in the shared blue scale (light = near, dark = far; range per frame = ground truth 2nd-98th percentile; predictions median-scaled to it). |
| `1_grids/selected_grid_transposed.png`, `selected_grid.png` | Hand-picked frames (400, f11), (401, f00), (403, f14), (404, f15), (405, f00), (406, f16), (407, f00) at 420 px, sorted by scene: rows = frames / columns = frames. |
| `2_accuracy/accuracy.csv` | AbsRel, RMSE (m), delta1 vs ground truth with 95% CI, and AbsRel / delta1 vs the teacher. 4 views, 200 images. |
| `3_latency/latency.png`, `latency.csv` | CPU latency vs view count N = 1, 2, 4, 8, 16: per image and per whole N-view pass, linear axes. FastViT and TinyViT ran on a different CPU than RepViT and DA3-GIANT, so compare their `speedup_vs_teacher` rather than raw seconds. `latency.csv` has every timing behind the plot (`timed_with` = the job a row came from, plus CPU, threads, encoder / head / total ms). |
