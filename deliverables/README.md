# Deliverables

Built from `results/` (see `results/README.md` for the protocol: ASE scenes 400-409, first 20 consecutive frames each, raw fisheye 700x700,
per-image median scaling, 1 view). Rebuild with the scripts in `code/` from the repo root:

```bash
python results/tools/build_results.py compare && python results/tools/build_results.py latency   # tables behind #2 and #3
python deliverables/code/make_grids.py            # 1. 10 grids
python deliverables/code/make_grids.py --select 400:11 401:0 403:14 406:16 --tile 420 --name selected_grid   # 1. hand-picked columns
python deliverables/code/make_grids.py --select 400:11 401:0 403:14 406:16 --tile 420 --transpose --name selected_grid_transposed   # same, rows = frames
python deliverables/code/make_accuracy_csv.py     # 2. accuracy table
python deliverables/code/make_latency_plot.py     # 3. latency plot
```

| # | Folder | What |
|---|---|---|
| 1 | `1_grids/scene<ID>_grid.png` | One grid per scene (10). Columns = the 20 frames. Rows = (scene, frame) label, input image, ground truth, DA3-GIANT, TinyViT, RepViT, FastViT. Depth in the shared blue scale (light = near, dark = far; range per frame = GT 2nd-98th percentile; predictions median-scaled to GT). `--tile` sets the tile size (default 192 px). `selected_grid.png` = (400,f11), (401,f00), (403,f14), (406,f16) at 420 px with large vertical row labels; `selected_grid_transposed.png` is the same four frames with the axes swapped (columns = image, ground truth, DA3-GIANT, TinyViT, RepViT, FastViT; rows = the frames). |
| 2 | `2_accuracy/accuracy.csv` | AbsRel, delta1, RMSE (m): mean over the 200 images, with 95% CI (bootstrap over the 10 scenes) and medians. Rows: DA3-GIANT, TinyViT, RepViT, FastViT. |
| 3 | `3_latency/latency.png` (+ `latency.csv`) | CPU latency vs view count N = 1,2,4,8,16 (views mode, 8 threads, fp32, depth-only head): per image and per whole N-view pass, linear axes. DA3-GIANT, TinyViT, RepViT; FastViT is not measured yet. |

Caveats: latency is scene 400 only for every model (RepViT: median of 3-5 repeats; TinyViT and DA3-GIANT: one timed run); the RepViT student was distilled from DA3-LARGE, the others from DA3-GIANT (to be corrected).
