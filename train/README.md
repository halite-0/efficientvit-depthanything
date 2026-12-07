# Stage-1 distillation: DA3-GIANT -> small student

One recipe for RepViT, TinyViT, FastViT and EfficientViT: same data, loss, optimizer and schedule; only the trunk differs. The student (trunk + shared cross-view adapter, `../student_models/`) replaces DA3's backbone and is trained to reproduce the frozen DA3-GIANT teacher's 4 feature layers on 4-view windows of ASE scenes. No depth labels; DA3's depth head stays frozen and is not part of the student.

## How it works
```
ASE scene -> 4-frame window -> rectified 700x700 pinhole, upright  [1, 4, 3, 700, 700]
                 |                                                       |
     frozen DA3-GIANT backbone                              student = trunk + adapter
     4 x (patch tokens [1,4,2500,3072],                     4 x (patch tokens [1,4,2500,3072],
          camera token [1,4,3072])                               camera token [1,4,3072])
                 +---------------------- feature loss ---------------------+
```
- **Tokens:** DA3 cuts each 700x700 view into 14-px patches (50x50 = 2,500 tokens) and outputs them at 4 layers; the depth head reads these. 3072 = a 1536 "local" half (within-view) + a 1536 "global" half (after cross-view attention). The camera token is one vector per view.
- **Teacher:** runs on all 4 views jointly (its cross-view attention is on), view 0 is the reference view, bf16 on GPU; targets are recomputed every step (caching them would take ~1.4 TB).
- **Student:** the trunk (single-image, pretrained) turns each view into 4 feature maps (strides 4/8/16/32); the adapter resizes them to the 50x50 grid, sums them, and runs 4 levels of a local attention block (within a view) and a global attention block (across the 4 views, on a 2x2-pooled grid, residual). Each level emits a local and a global half (3072 wide). The only part where views exchange information is the global blocks. Camera tokens are zeros (pose is not distilled; the depth head never reads them).
- **Sizes:** trunk 15.0M (EfficientViT-B2), 20.4M (FastViT-SA24), 20.7M (TinyViT-21M), 22.4M (RepViT-M2.3) + adapter ~8.8M. Trunks take the 700 px image directly, except TinyViT, which resizes to 512 inside (its pretraining size). Trunk BatchNorm stays frozen (small batches).

## Run it
1. **Paths.** `cp train/paths.example.env train/paths.env` and fill it in: `PYTHON`, `DATA_ROOT` (folder with scene folders `0..399`, each with `rgb/vignette*.jpg`), `OUT_ROOT` (checkpoints are 100-500 MB), and where the weights are (step 2).
2. **Weights, once.** On a node with internet (compute nodes may be offline), into a cache (`HF_HOME`) or as plain files:
   - Teacher: `HF_HOME=<dir> python -c "from huggingface_hub import snapshot_download as d; d('depth-anything/DA3-GIANT')"` (~5 GB), or put a folder with `config.json` + `model.safetensors` anywhere and set `TEACHER=<folder>` in `paths.env`.
   - Trunk (timm): `HF_HOME=<dir> python -c "import timm; timm.create_model('repvit_m2_3.dist_450e_in1k', pretrained=True)"` (`fastvit_sa24.apple_dist_in1k`, `efficientvit_b2.r288_in1k` for the others), or pass a checkpoint file: `STUDENT_KWARGS='{"trunk_weights": "/path/ckpt.pth"}'`.
   - TinyViT: `git submodule update --init student_models/TinyViT`; its official weights go to `$TORCH_HOME`.
3. **Check (CPU, no weights needed).**
   ```bash
   export PYTHONPATH=.
   python -m train.test_data
   python -m train.test_student --student repvit --student-kwargs '{"pretrained_encoder": false, "trunk_res": 224}' --size 224
   ```
4. **Smoke test (GPU, ~10 min).** Own output folder, so the real run never resumes from it:
   ```bash
   STUDENT=repvit RUN_NAME=smoke EXTRA_ARGS="--cam-weight 0 --max-steps 200 --val-windows 8" sbatch -t 00:45:00 train/run_train.sh
   ```
   Look at `sec_per_step`, `max_mem_gb` and the `[val]` line in `<OUT_ROOT>/smoke/log.jsonl`.
5. **Train.** `STUDENT=repvit EXTRA_ARGS="--cam-weight 0" sbatch train/run_train.sh` with `STUDENT` = `repvit | tinyvit | fastvit | efficientvit`.
   It resumes from `<OUT_ROOT>/<student>/last.pt`, so after a time-limit stop (exit code 3) submit the same line again. Edit the `#SBATCH` lines in `run_train.sh` for your cluster (it first checks paths, data and weights, and says what is missing).

## Settings (defaults; the flag changes them)
| | Value | Notes |
|---|---|---|
| Scenes | 0-399 minus the 7 with < 64 frames (26, 31, 49, 78, 113, 132, 271) -> 393 | first 360 train (ids 0-366), next 20 val (367-386), last 13 unused. Test is separate: scenes 400-409, first 20 frames each |
| Frames | 16 windows x 4 frames per scene, drawn once (seed 0) and stored in the manifest | the scene is cut into 16 equal stretches, one window each, random gap of 3-12 frames (capped to fit; a 64-frame scene uses gap 1) so the 4 views overlap (a gap of 3-12 frames is roughly 0.4-1.5 m of camera motion and 15-50 deg of turn); identical for every student |
| Images | 704x704 fisheye -> 700x700 pinhole in one resampling, focal 295.9 px (native 297.6 x 700/704 = scaled, not cropped), 100 deg FOV, rotated upright, ImageNet-normalized | black corners = outside the fisheye's image circle; random horizontal flip, the same for all 4 views (`--no-flip`) |
| Step / epoch | batch = 1 scene = 4 views; epoch = 5,760 steps; `--epochs 20` = 115,200 steps | no gradient accumulation |
| Loss | per DA3 layer (4): RMSE(LN(s), LN(t)) + 1.0 x (1 - cos(LN(s), LN(t))) + 1.0 x RMSE(camera tokens); summed | LN = the depth head's own LayerNorm (`head.norm`), so tokens are compared in the form the head reads and no layer dominates by scale; RMSE = sqrt(MSE + 1e-8); `--cos-weight`, `--cam-weight` (use 0: the adapter's camera tokens are zeros) |
| Optimizer | AdamW, betas (0.9, 0.999), weight decay 0.01, grad clip 1.0 | one learning rate for trunk and adapter, no frozen trunk, same for every student (`--lr --wd --clip`) |
| LR schedule | peak 3e-4; linear warmup over epoch 1 (5,760 steps), then cosine to 2% of peak (6e-6) at the last step | halfway through the decay ~1.5e-4; the long warmup protects the pretrained trunk from the random adapter's early gradients (`--warmup-epochs`, `--lr-floor`) |
| Precision | bf16 autocast on GPU, loss in fp32 | student outputs are cast to fp32 because DA3 runs its head with autocast off |
| Validation | each epoch: loss on all 320 val windows + depth agreement with the teacher (AbsRel, delta1 through the frozen head) on 16 windows | `best.pt` = lowest val loss (`--select-by depth_absrel` for depth AbsRel) |

## Cost (measured: `repvit` with GIANT, 700 px x 4 views, one L40S 46 GB)
0.47 s/step, 14.8 GB peak -> ~15 h for 115,200 steps (~16 h with validation): 3 chained jobs on a 6 h partition (`TIME_BUDGET_MIN` 330 saves and exits after ~42,000 steps). `--epochs 10` halves it. MIT Engaging: `mit_normal_gpu` max 6 h; `mit_preemptable` max 48 h but jobs can be stopped (needs `sbatch --requeue`; resuming loses at most ~500 steps; not tested).

## Optional: depth fine-tuning (stage B)
If feature loss plateaus or depth agreement is poor: `EXTRA_ARGS="--cam-weight 0 --depth-start-frac 0.75 --select-by depth_absrel"`. For the last 25% of steps the loss adds `1.0 x SILog + 0.5 x gradient matching` of the student's depth vs the teacher's, computed through DA3's frozen depth head (ray branch skipped). At the switch `best.pt` is copied to `best_stageA.pt` and the best tracker restarts, so you end with a fine-tuned and a feature-only model. Memory and time per step are higher than stage A (not measured yet).

## Outputs (`<OUT_ROOT>/<student>/`)
`log.jsonl` (loss, per-layer rmse/cos, lr, grad norm, `sec_per_step`, `max_mem_gb`, stage; one `val` record per epoch), `last.pt` (resume), `best.pt`, `final.pt`, `args.json`, and `best_stageA.pt` / `last_stageA.pt` with stage B. Checkpoints store `student_config`, so the adapter's `load_student_checkpoint` can rebuild the model. Healthy run: val loss falls, `L3/cos` rises towards 1, depth AbsRel vs teacher falls.

## Things to know
- Training always uses 4-view windows; evaluating on single images runs the adapter with one view (its cross-view blocks then only see that image).
- Pose is not distilled: the student's camera outputs are meaningless.
- TinyViT's trunk sees 512 px, the others 700 px; say so when comparing students.
- Call `student.reparameterize()` on RepViT / FastViT after loading weights and before CPU timing or evaluation.
- Test frames and any z-depth ground truth must use the same geometry as training (focal 295.9 px, 700x700); the evaluation scripts are not part of this folder.

## Files
| File | What |
|---|---|
| `data.py` | `ASEWindows` dataset (rectify, rotate, flip, normalize) and the per-epoch loader |
| `make_manifest.py`, `manifests/ase_stage1_seed0.json` | draws the fixed frame windows; the JSON is what every student trains on (rerun only to change the rules) |
| `calibration/ase_pinhole_700.npz` | fisheye -> pinhole sampling map (`python -m train.data --build-calibration` rebuilds it; needs `projectaria_tools`) |
| `teacher.py` | loads the frozen DA3, teacher features, depth through the head |
| `losses.py` | feature loss and the stage-B depth loss |
| `train.py` | the training loop (`python -m train.train --help`) |
| `students/__init__.py`, `students/adapter.py` | student registry and the contract a student follows; maps the 4 names onto `student_models/` |
| `run_train.sh`, `paths.example.env` | Slurm script and its paths template |
| `test_data.py`, `test_student.py` | data checks; student contract check (shapes, gradients, cross-view mixing, parameter count) |
| `../student_models/` | the shared adapter and trunk registry (own README); a new trunk is one line in `trunks.py` |

Local only, git-ignored: `paths.env`, `dev/`.
