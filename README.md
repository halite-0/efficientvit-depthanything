# Distilling Depth Anything 3 into small CPU students

Depth Anything 3 (DA3-GIANT, 1.1B parameters) predicts very good depth but takes ~30 s per image on a CPU, almost all
of it in its ViT encoder. We replace that encoder with a ~30M-parameter student (a pretrained mobile trunk + a shared
cross-view adapter), trained to reproduce the frozen teacher's 4 feature layers on Aria Synthetic Environments (ASE).
DA3's depth head is kept frozen and shared, so student and teacher differ only in the encoder.

Four students were trained with one recipe and scored with one evaluation: **RepViT-M2.3, TinyViT-21M, FastViT-SA24
and EfficientViT-B2**. `main` holds the shared code, the combined figures and tables (`deliverables/`) and a laptop demo;
each student's raw results live on its own branch, and all four are combined on `results-consolidation` (see [Branches](#branches)).

## What is on `main`
| Folder | What | Docs |
|---|---|---|
| `train/` | Stage-1 distillation: data (rectified 700x700 pinhole ASE, 4-view windows), the shared adapter, the 4 trunks, loss, training loop, Slurm script | [`train/README.md`](train/README.md) |
| `evaluation/` | Shared test set (ASE 400-409, first 20 frames, 200 images), accuracy (GPU) and CPU latency scripts that write the team CSVs | [`evaluation/README.md`](evaluation/README.md) |
| `deliverables/` | Combined figures and tables for all four students: depth-map grids (input, ground truth, DA3-GIANT, each student), accuracy table, latency plot, and the scripts that rebuild them | [`deliverables/README.md`](deliverables/README.md) |
| `demo/` | Laptop demo: webcam or photo, any student vs DA3-GIANT side by side with CPU times | [Demo](#demo-any-student-vs-da3-giant-on-a-laptop) |
| `profile_code/` | `torch.profiler` run of DA3 on DTU, used to find where the teacher's time goes | docstring of `profile_dtu_da3.py` |
| `Depth-Anything-3/` | Vendored DA3 source (never edited) | upstream README |

## Run the experiment
All commands from the repo root; details and settings are in the two folder READMEs.

1. **Set up paths and weights:** `cp train/paths.example.env train/paths.env`, fill in `PYTHON`, `DATA_ROOT` (ASE scenes `0..399`),
   `OUT_ROOT`, `TEST_ROOT` (ASE scenes `400..409`, with `rgb/` and `depth/`). Cache DA3-GIANT and the timm trunk on a node with internet
   ([`train/README.md`](train/README.md#run-it), steps 1-2).
2. **Check, then smoke-test (~10 min GPU):**
   ```bash
   export PYTHONPATH=.
   python -m train.test_data
   STUDENT=tinyvit RUN_NAME=smoke EXTRA_ARGS="--cam-weight 0 --max-steps 200 --val-windows 8" sbatch -t 00:45:00 train/run_train.sh
   ```
3. **Train (~15 h on one L40S; 3 chained 6 h jobs, each stops with exit code 3 and the next resumes from `last.pt`):**
   ```bash
   STUDENT=tinyvit EXTRA_ARGS="--cam-weight 0" sbatch train/run_train.sh       # repvit | tinyvit | fastvit | efficientvit
   ```
4. **Evaluate** (`NAME` = the model's name in the CSVs):
   ```bash
   NAME=tinyvit_21m CKPT=$OUT_ROOT/tinyvit/best.pt sbatch evaluation/run_accuracy.sh                  # ~15 min GPU
   MODE=sweep   NAME=tinyvit_21m CKPT=$OUT_ROOT/tinyvit/best.pt sbatch evaluation/run_latency.sh      # ~1-2 h CPU
   MODE=testset NAME=tinyvit_21m CKPT=$OUT_ROOT/tinyvit/best.pt sbatch evaluation/run_latency.sh
   ```
   Results go to `results/accuracy_4views.csv`, `results/latency_vs_views.csv`, `results/latency_testset_4views.csv` and
   `results/eval/<NAME>/` (`summary.json`, `per_image.csv`, `depthmaps/`). Commit those on your branch.

## Results (standardized recipe, as committed on each branch)
The same numbers, plus figures, are in [`deliverables/`](deliverables/README.md) (`2_accuracy/accuracy.csv`, `3_latency/latency.png`),
built from the combined `results/` on the `results-consolidation` branch.

Accuracy: 200 test images in 4-view groups, per-image median scaling, mean with a 95% interval from resampling scenes.

| Student | Params | AbsRel vs GT [95% CI] | RMSE vs GT (m) | δ1 vs GT | AbsRel vs teacher | Branch |
|---|---|---|---|---|---|---|
| FastViT-SA24 | 29.1M | 0.0467 [0.038, 0.057] | 0.201 | 0.974 | 0.0456 | `fastvit` |
| TinyViT-21M | 29.6M | 0.0494 [0.041, 0.059] | 0.218 | 0.974 | 0.0483 | `tinyvit-stage1` |
| RepViT-M2.3 | 31.2M | 0.0528 [0.043, 0.065] | 0.204 | 0.975 | 0.0513 | `RepViT` |
| EfficientViT-B2 | 23.7M | 0.0698 [0.055, 0.087] | 0.262 | 0.956 | 0.0684 | `efficientvit` |
| DA3-GIANT (teacher) | 1.1B | 0.0063 | 0.063 | 0.998 | | |

CPU latency (`latency_vs_views.csv`, scene 400, 700x700, 8 threads, fp32, encoder + depth-only head): speedup over DA3-GIANT
timed in the same job. Each sweep ran on whichever node Slurm gave it, so compare these ratios, not raw milliseconds across rows.

| Student | CPU | 1 view | 4 views | 16 views | Encoder only, 1 view |
|---|---|---|---|---|---|
| FastViT-SA24 | EPYC 9654 | 10.0x | 14.4x | 23.4x | 43.6x |
| TinyViT-21M | EPYC 9654 | 9.0x | 12.1x | 20.6x | 31.1x |
| RepViT-M2.3 | EPYC 9474F | 9.0x | 13.3x | 23.5x | 33.5x |
| EfficientViT-B2 | EPYC 9474F | 9.8x | 14.5x | 24.5x | 46.9x |

- FastViT, TinyViT and RepViT are within each other's confidence intervals; EfficientViT-B2 is clearly less accurate.
- The shared depth head is a fixed cost (~60-70% of a student's time), which is why end-to-end speedups are far below encoder speedups.
- TinyViT's trunk runs at 512 px inside (its pretraining size), the others at 700 px.
- Scored checkpoints differ slightly: `best.pt` for TinyViT (step 115,200), FastViT (109,440) and EfficientViT (115,200); `final.pt` for RepViT.

## Branches
Each teammate works on their own branch; `main` gets the shared code. Pull a branch's results without switching to it with
`git show origin/<branch>:<path>`, or check out a single folder with `git checkout origin/<branch> -- <path>`.

| Branch | Author | What is there | Notes |
|---|---|---|---|
| `main` | team | Shared `train/`, `evaluation/`, combined `deliverables/` and the `demo/` | This README |
| `tinyvit-stage1` | radiaw | TinyViT-21M results: `results/accuracy_4views.csv`, both latency CSVs (sweep **and** test set), `results/eval/tinyvit_21m/` with 200 depth maps; `tinyvit/README.md` (ORCD steps), training log `tinyvit/results/stageA/log.jsonl` | Only branch with the test-set latency CSV |
| `fastvit` | gracewang | FastViT-SA24 results: `results/accuracy_4views.csv`, `results/latency_vs_views.csv`, `results/eval/fastvit_sa24/` | Same layout as above |
| `RepViT` | joycequ | RepViT-M2.3 results: `results/accuracy_4views.csv`, `results/latency_vs_views.csv`, `results/eval/repvit_m2_3/` | Same layout as above |
| `efficientvit` | halite-0 | EfficientViT-B2 results: `efficientvit_unified/results/accuracy_4views.csv`, `latency_vs_views.csv`, `eval/efficientvit_b2/` | Note the `efficientvit_unified/` prefix |
| `results-consolidation` | joycequ | All four students and DA3-GIANT in one layout: `results/accuracy_4views.csv`, `results/latency_vs_views.csv` (`timed_with` = which job a row came from), `results/<model>/` (`per_image.csv`, `summary.json`, `depthmaps/`), the rectified test inputs and ground-truth depth maps; `deliverables/without_efficientvit/` | The source of `deliverables/`; see `results/README.md` there |

**Weights:** each student's trained checkpoint (`best.pt`, the one scored above) belongs on that student's own branch, tracked
with Git LFS (never on `main`), so the evaluation and the demo can be rerun without training. Run `git lfs install` once, then
`git lfs pull` on the branch to download the real files. Committed so far:

| Student | Branch | Checkpoint |
|---|---|---|
| FastViT-SA24 | `fastvit` | `weights/fastvit_sa24/best.pt` |
| EfficientViT-B2 | `efficientvit` | `efficientvit_unified/weights_unified/efficientvit/best.pt` |
| TinyViT-21M | `tinyvit-stage1` | `tinyvit/weights/best.pt` |
| RepViT-M2.3 | `RepViT` | not yet committed (`final.pt`) |

**Combining the CSVs:** every student branch has its own copy of `results/accuracy_4views.csv` and `results/latency_vs_views.csv`;
`results-consolidation` already holds the merged tables. When merging them, keep the union of rows: one `DA3-GIANT teacher_vs_gt` accuracy row (identical on all branches), but keep each
latency DA3-GIANT row, since each belongs to the sweep that ran on its own CPU.

## Demo: any student vs DA3-GIANT on a laptop
**Recording:** [screen recording of the demo on a laptop](https://drive.google.com/file/d/1DGic8gARBEzX2teDAdleTVF8Pet8ragq/view?usp=sharing) (Google Drive), shown with
TinyViT. It shows what the script below does when run on your own machine: take a webcam photo, run a student and DA3-GIANT
on the CPU, and compare the depth maps and times side by side.

**Run it yourself** (from the repo root). `demo/live_demo.py` takes any student checkpoint from `train/` (RepViT, TinyViT,
FastViT or EfficientViT `best.pt`, from that student's branch, see [Weights](#branches)); DA3-GIANT is downloaded from Hugging Face on first use (~5 GB):
```bash
pip install "moviepy<2" plyfile trimesh e3nn evo pillow_heif opencv-python timm
PYTHONPATH=. python demo/live_demo.py --ckpt best.pt --camera        # webcam: SPACE = capture + run, q = quit
PYTHONPATH=. python demo/live_demo.py --ckpt best.pt --image photo.jpg
```
- Output: a window and `demo_out/<photo>_<trunk>.png` with photo | student | DA3-GIANT, each model's time, and the speedup.
  The student is named from the checkpoint (e.g. TinyViT-21M; `--name` overrides it), and RepViT / FastViT are fused
  (`reparameterize()`) as in the evaluation. Camera mode also saves the raw capture as `demo_out/captureNNN.jpg`, so the same
  photo can be rerun with `--image`, e.g. with another student's checkpoint.
- Each photo is center-cropped and resized to 700x700 and run as a single view through the same frozen depth head.
- Depth is relative: the student is median-scaled to DA3, and both are coloured on DA3's 2nd-98th percentile range (light = near,
  dark = far). `--color-ref student` uses the student's range instead (saved as `..._sref.png`).
- `demo_out/` is git-ignored: captures can show people, so don't commit them.
- `--no-teacher` runs the student only; `--threads` sets the CPU threads (default 8, as in the latency CSVs).
- The extra packages are needed because loading DA3 imports its export modules; pycolmap is not needed (the demo stubs it out).
- Laptop times are illustrative, not comparable with the latency CSVs: on Apple CPUs in particular, DA3's large matrix products
  speed up much more than the students, so the measured speedup is smaller (~3-4x on an Apple laptop vs ~9x for one view on the cluster).

## Things to know
- Checkpoints (`.pt`) go only on their student's branch, through Git LFS (see [Branches](#branches)). Do not commit `.npz` depth dumps
  or raw ASE data anywhere; the repository is public and ASE data is not ours to redistribute.
- Test scenes 400-409 are never used for training, validation or model selection.
- The students predict relative depth (like DA3); all metrics median-scale each prediction first.
- Pose and camera rays are not distilled; only depth through DA3's head is meaningful.
