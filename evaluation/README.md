# Shared evaluation

One script for every student, so all results use the same test set, geometry and metrics. Each run adds its rows to a shared CSV in `results/` (a rerun of the same model replaces its old rows). Commit the CSV after your run, and pull before you run, so the team keeps one table.

## Test set
- ASE scenes **400-409**, the **first 20 frames** of each (frames 0-19): **200 images**
- Same geometry as training (`train/data.py`): fisheye resampled to a **700x700 upright pinhole** image (focal ~295.9 px)
- Ground truth: ASE depth on the same sampling grid (nearest neighbor), converted from ray distance to **z-depth** (`z = r / ||K^-1 [u, v, 1]||`), in meters. Depth 0 and 65535 and pixels outside the fisheye image are invalid.

## What is measured
| Script | Input | Output CSV |
|---|---|---|
| `evaluate.py` (GPU) | each scene as 5 groups of **4 views** (frames 0-3, 4-7, ...), every image scored once | `results/accuracy_4views.csv` |
| `latency.py --mode sweep` (CPU) | scene 400 from its first frame: N views = frames 0..N-1, **N = 1, 2, 4, 8, 16** | `results/latency_vs_views.csv` |
| `latency.py --mode testset` (CPU) | all **50 four-view groups** of the test set | `results/latency_testset_4views.csv` |
| `profile_full.py` (CPU) | scene 400 from its first frame: **N = 1, 2, 4, 8, 16** views, DA3-GIANT and every student, each with the original and optimized depth head | `results/latency_full_profile.csv` |

- **Accuracy:** per image, the prediction is median-scaled to the reference, then AbsRel, RMSE (m) and δ1 (max(d/d̂, d̂/d) < 1.25). Reported as the mean over the 200 images, with a 95% interval from 1000 scene resamples. Rows: `student_vs_gt`, `student_vs_teacher` (inside the fisheye image) and `teacher_vs_gt` (stored once under `DA3-GIANT`).
- **Latency:** CPU, **8 threads, fp32**, 700x700, **encoder + DA3's depth-only head** (ray branch skipped), student fused with `reparameterize()`. Loading and rectifying images isn't timed. Sweep: median of 5 runs (3 above 4 views) after warmups. Test set: mean over the 50 groups. DA3-GIANT is timed in the same job on the same CPU, and `speedup_vs_teacher` is computed from that. These numbers use the original fp32 head; head optimizations are measured separately (see the last section).
- Both models always see the same views, and DA3 uses view 0 as its reference view (`train/teacher.py`).

## Run it (from the repo root)
1. Add the test data folder to `train/paths.env`: `TEST_ROOT=/path/to/ase_400_409` (scene folders `400..409`, each with `rgb/` and `depth/`).
2. Submit (`NAME` = the model name in the CSV, `CKPT` = your `best.pt`):
   ```bash
   NAME=fastvit_sa24 CKPT=$OUT_ROOT/fastvit/best.pt sbatch evaluation/run_accuracy.sh
   MODE=sweep   NAME=fastvit_sa24 CKPT=$OUT_ROOT/fastvit/best.pt sbatch evaluation/run_latency.sh
   MODE=testset NAME=fastvit_sa24 CKPT=$OUT_ROOT/fastvit/best.pt sbatch evaluation/run_latency.sh
   ```
   Accuracy takes ~15 min on an L40S. Each CPU job takes ~1-2 h, almost all of it DA3-GIANT.
3. Commit the updated `results/*.csv`.

Compare CPU times only between rows with the same `hardware` and `threads`. Details per image are saved in `results/eval/<NAME>/` (`per_image.csv`, `summary.json`, and `depthmaps/`).

**Depth maps for figures:**
- `results/eval/<NAME>/depthmaps/<scene>_<frame>.png`: the student's 200 depth maps, 700x700 in the team's blue colormap, median-scaled to the ground truth and sharing its color range. About 25 MB, so commit them with the CSV (this is where all deliverables live).
- `consistent_depthmaps/<NAME>/` (git-ignored; set `DEPTH_DIR` to change; ~0.5 GB per model because it contains ASE data): `<scene>.npz` with `frames`, `gt` (z-depth in m), raw `teacher`/`student` maps (float16, [20, 700, 700]) and per-image median scales (`student * student_vs_gt_scale[:, None, None]` is in meters), plus `previews/teacher/` with the same kind of PNGs for DA3-GIANT. Copy to your laptop with `scp -r <cluster>:<repo>/consistent_depthmaps/<NAME> consistent_depthmaps/`.

## Decoder (depth head) optimization

`profile_full.py` times DA3-GIANT and every student with the original depth head and with optimized heads. **Only the decoder changes**: all encoders stay unchanged, in fp32. The head is the same frozen module for every model, so it is timed once per view count and added to each encoder's time (same method as `latency.py`).

| Head variant | What changes |
|---|---|
| `fp32` | original head (this is the `latency.py` setup) |
| `fp32_channels_last` | weights and activations in channels-last (NHWC) memory format |
| `bf16` | bf16 autocast; the last 1x1 conv and the output activation stay fp32 |
| `bf16_channels_last` | both |
| `*_compile` | any of the above plus `torch.compile` (needs a C++ compiler) |

- The variants come from `make_head_fast(head, bf16=True, channels_last=True, compile=False)` in `train/teacher.py`. `evaluate.py` and `latency.py` do not use it, so the accuracy and latency tables above are unchanged.
- Students are built with **random weights**: latency doesn't depend on the weights, so no checkpoints are needed. The accuracy of the bf16 head with trained weights is not measured here. `depth_rel_diff_max_head_*` only compares each variant's depth to the fp32 head's on the same features.
- Columns: `encoder_ms`, `head_<variant>_ms`, `total_head_<variant>_ms`, `speedup_vs_own_fp32_head__head_<variant>` and `speedup_vs_teacher__head_<variant>`. `total_head_fp32_ms` is the original latency.

**Run it (from the repo root):**
```bash
PYTHONPATH=. python -m evaluation.profile_full --data-root $TEST_ROOT --threads 8 \
    --head-variants fp32 bf16_channels_last --views 1 2 4 8 16
```
`--head-variants` must start with `fp32`. Add `--no-teacher` to skip DA3-GIANT, which takes almost all of the run time (~10 min per pass at 16 views). The committed results are in `deliverables/3_latency/latency_full_profile.csv`.

Compare rows only with the same `hardware`, `threads` and `torch`.