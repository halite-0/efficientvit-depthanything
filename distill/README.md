# DA3 → RepViT distillation

Goal: fast CPU depth. Replace Depth Anything 3's DINOv2 ViT-L encoder (teacher, frozen) with a small RepViT + adapter (student), following EfficientViT-SAM. The student emits DA3-backbone-shaped features, so the depth head is untouched.

## Setup (stage 1)
- Student `repvit_m1_5` (18.9M params) trained to match the teacher's 4 intermediate feature layers (MSE + cosine, plus camera token). No depth labels.
- Data: Aria Synthetic Environments, scenes 0–99, frame stride 10, all for training (no held-out split).
- Mixed input shapes: 700x700, 504x504, 672x672, 700x504, 504x700; ~20k tokens/batch (batch 8–15).
- 20k steps, lr 5e-4, 500 warmup, bf16.

## Key decisions / caveats
- **Resolution:** biggest size without upsampling (704 frames → 700x700, multiple of 14). Mixed with 504x504 (DA3 base), 672x672 (teacher's token ceiling) and native-scale crops 700x504 / 504x700. Requests larger than the frame are clamped. Batch size per bucket keeps tokens/step ~constant.
- **Monocular student:** DA3 has cross-view attention from block 8, so teacher targets are computed with 1 view per scene. Multi-view consistency is lost (unmeasured).
- 700x700 is 2500 tokens, ~8% above DA3's largest trained shape (2304). If teacher features look unreliable there, make 672x672 the top bucket (unchecked).
- Don't edit the vendored `Depth-Anything-3/`. Compute nodes may lack internet, so cache DA3-LARGE and timm RepViT weights on the login node first.
- ASE: frames are `rgb/vignette*.jpg` (fisheye distortion unchecked); depth is uint16 PNG, mask 0 and 65535 (invalid). Not used in stage 1.

## Run
```bash
sbatch distill/run_stage1.sh                              # from repo root; resumable from runs/stage1/last.pt
PYTHONPATH=. env/bin/python -m distill.plot_loss runs/stage1
```
Slurm logs: `logs/`.

### Run 2: 400 scenes, 320/40/40 train/val/test split (outputs in `runs/stage1_s320/`)
```bash
sbatch distill/download_ase.sh        # scenes 100-399 -> ~/orcd/scratch/ase_0-399 (0-99 symlinked from home)
python distill/make_split.py --root ~/orcd/scratch/ase_0-399 --n 400 --val 40 --test 40 --seed 0   # -> distill/splits/
sbatch distill/run_stage1_split.sh    # baseline, per-view student, 20 epochs; depth check on held-out val scenes
sbatch distill/run_stage1_xview.sh    # same + cross-view attention (4 views/sample) -> runs/stage1_s320_xview/
```
Test-scene eval (never used for training or tuning) and CPU latency, writing `eval_test.json` / `latency.json` next to the checkpoint:
```bash
sbatch distill/run_eval_stage1.sh     # CKPT=runs/stage1_s320/last.pt; accuracy vs teacher and vs GT depth (median-aligned)
sbatch distill/run_latency.sh         # student vs teacher on 8 CPU threads, 504 and 700 px
```
Figures: `python -m distill.visualize_eval runs/stage1_s320` (summary plots, instant) and `sbatch distill/run_visualize.sh` (RGB/GT/teacher/student/error grid for best→worst test scenes).
`--epochs N` sets steps = N × n_images / mean images per step. Cross-view: `CrossViewAttn` in `models.py` (global attention over all views' 2x-pooled tokens, residual, zero-init so it starts as the baseline); teacher targets are computed with the same views together. The xview log also has `depth_sanity_mv` (multi-view depth vs multi-view teacher).

## Results (run 2: `runs/stage1_s320/`, `runs/stage1_s320_xview/`; run 1 in `runs/stage1/`)
Files per run: `last.pt` (gitignored), `log.jsonl`, `loss.png`, `eval_test.json`, `eval_summary.png`.

**Data split:** We used ASE scenes 0–399 and randomly split them by scene (seed 0) into 320 train / 40 val / 40 test, taking every 10th frame, so train is ~18.9k images and test is 2,066. Val was only used for the quick held-out depth check during training, and test was only touched for the final eval (never for training or tuning).

**Accuracy (baseline, 40 test scenes, 2,066 frames, 700x700)**
- Against ground truth (AbsRel / delta1), the student gets 0.211 / 0.688 and the teacher gets 0.196 / 0.727. So the student is only 0.014 AbsRel / 0.04 delta1 behind the teacher, which is pretty close.
- Training went smoothly: loss dropped from ~320 to 5.8 and last-layer cosine got to 0.991.

**Speed (CPU, 8 threads, fp32, batch 1)**
- Backbone is way faster: 20x at 504 px, 26x at 700 px.
- But the full depth pipeline is only 2.2x (504) and 2.4x (700) faster, since the depth head ends up taking most of the time now.

**Cross-view student (4 views, extra attention block)**
- Didn't really work. Loss got stuck at ~67 vs 5.8 for the baseline.
- Almost all the error is in the deepest layer's patch and camera-token features. Best guess (from claude) is that the teacher's late features depend on the other views and on which view it picks as the reference, and one small attention block can't reproduce that. Haven't verified this.
- On the test set vs ground truth it gets 0.267 / 0.606 with 1 view and 0.268 / 0.600 with 4 views (baseline: 0.211 / 0.688), so giving it 4 views doesn't help at all.
- Multi-view does seem to help the teacher, so there's probably something off with (claude's) design here. Will iterate on this if time permits.

**Run 1** (100 scenes, no split, 20k steps): loss 323 → 6.3; depth vs teacher AbsRel 0.076 / delta1 0.960 on training images only, so not comparable to the test numbers above.

## Not done yet
Stage 2 (end-to-end fine-tune with the depth head, which now dominates CPU time); a pinhole-camera dataset for trustworthy ground-truth numbers (ASE frames are fisheye); diagnosing the cross-view scale mismatch.
