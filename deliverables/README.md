# Deliverables

Built from `results/` (protocol and caveats in `results/README.md`). Rebuild from the repo root:

```bash
python deliverables/code/make_accuracy_csv.py      # 2_accuracy/accuracy.csv
python deliverables/code/make_latency_plot.py      # 3_latency/latency.png
python deliverables/code/make_grids.py --tile 192 --transpose --name all_images_grid \
    --select $(for s in $(seq 400 409); do for f in $(seq 0 19); do echo -n "$s:$f "; done; done)   # 1_grids: all 200 images
python deliverables/code/make_grids.py --select 400:11 403:14 405:0 406:16 407:0 --tile 420 --transpose --name selected_grid_transposed
python deliverables/code/make_grids.py --select 400:11 403:14 405:0 406:16 407:0 --tile 420 --name selected_grid
python deliverables/code/make_grids.py --select 400:11 403:14 405:0 406:16 407:0 --tile 420 --transpose --common-range 0.4 8 --name selected_grid_common_scale
```
(needs `matplotlib` and `Pillow`.)

| Folder | What |
|---|---|
| `1_grids/all_images_grid.png` | All 200 test images, one row each: (scene, frame) label, then columns Image, Ground truth, DA3-GIANT, TinyViT, RepViT, FastViT, EfficientViT. Depth in the shared blue scale (light = near, dark = far; range per frame = ground truth 2nd-98th percentile; predictions median-scaled to it). |
| `1_grids/selected_grid_transposed.png`, `selected_grid.png` | Five hand-picked frames, sorted by scene: (400, f11) typical mid-range room, (403, f14) furniture-rich with a wide depth range, (405, f00) cluttered and the hardest of the five, (406, f16) close wall, (407, f00) far open room. Transposed = rows are frames; the other has frames as columns. Each frame is colored over its own range (ground truth 2nd-98th percentile) and has its own depth scale in meters (right of each row / under each column), so colors are comparable across models within a frame but not across frames. |
| `1_grids/selected_grid_common_scale.png` | The same frames on ONE depth range (0.4-8 m) with a single scale bar at the right, so colors mean the same depth in every row. Close frames such as (406, f16) look pale. The other students' depth is recovered from their PNG colors (8-bit accuracy; the ~2% of pixels clipped at each end of a frame's range stay clipped). |
| `2_accuracy/accuracy.csv` | AbsRel, RMSE (m), delta1 vs ground truth with 95% CI, and AbsRel / delta1 vs the teacher. 4 views, 200 images. |
| `3_latency/latency.png`, `latency.csv` | CPU latency vs view count N = 1, 2, 4, 8, 16: per image and per whole N-view pass, linear axes. The DA3-GIANT line is the teacher as timed in FastViT's job (EPYC 9654), where it rises steadily with N; RepViT and EfficientViT were timed on a faster CPU (EPYC 9474F) and FastViT and TinyViT on the 9654, so the gap between the RepViT / EfficientViT lines and DA3-GIANT overstates their speedup, and raw seconds are only directly comparable between FastViT and TinyViT, and between RepViT and EfficientViT (use `speedup_vs_teacher` in `latency.csv`, which compares each student with the teacher from its own job). `latency.csv` has every timing behind the plot (`timed_with` = the job a row came from, plus CPU, threads, encoder / head / total ms). |

## Without EfficientViT
`without_efficientvit/` (on the `results-consolidation` branch only, not on `main`) repeats the figures and tables with EfficientViT left out (same `1_grids/`, `2_accuracy/`, `3_latency/` layout; the full set above is unchanged). Rebuild with `--exclude` and `--out-dir`:
```bash
D=deliverables/without_efficientvit
python deliverables/code/make_accuracy_csv.py --exclude efficientvit_b2 --out-dir $D/2_accuracy
python deliverables/code/make_latency_plot.py --exclude efficientvit_b2 --out-dir $D/3_latency
python deliverables/code/make_grids.py --exclude efficientvit --out-dir $D/1_grids --select 400:11 405:0 406:16 407:0 --tile 420 --transpose --name selected_grid_transposed
```
(the other grids use the same flags; this set's selected grids use four frames, (400, f11), (405, f00), (406, f16) and (407, f00), where the full set uses five. `all_images_grid.png` here has a scale bar per row.)
