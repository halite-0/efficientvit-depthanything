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
`--epochs N` sets steps = N × n_images / mean images per step. Cross-view: `CrossViewAttn` in `models.py` (global attention over all views' 2x-pooled tokens, residual, zero-init so it starts as the baseline); teacher targets are computed with the same views together. The xview log also has `depth_sanity_mv` (multi-view depth vs multi-view teacher).

## Results of run 1 (`runs/stage1/`, 100 scenes, no split)
- `last.pt`: final checkpoint (step 20000). `log.jsonl`: per-step metrics. `loss.png`: curves.
- Loss 323 → 6.3; last-layer feature cosine 0.99.
- Depth vs teacher at step 20000: AbsRel 0.076, delta1 0.960 (**training images only**, not held-out).

## Not done yet
Held-out / ground-truth eval, CPU latency, stage 2 (end-to-end fine-tune with the depth head).
