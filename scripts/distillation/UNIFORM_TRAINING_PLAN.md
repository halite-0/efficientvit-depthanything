# Uniform distillation plan: DA3-GIANT -> 4 efficient students

Branch: `adapter-plugin`. The adapter is implemented (see "Adapter interface"); training and
evaluation scripts are owned by teammates.

Goal: train TinyViT, RepViT, FastViT and EfficientViT (MIT Han Lab) with **one identical recipe**,
so that the only difference between students is the trunk. Then compare accuracy (poster eval)
and CPU latency fairly.

---

## Decided design

### Teacher / frozen parts
- Teacher: `depth-anything/DA3-GIANT`. **Everything in DA3 is frozen**: encoder, DualDPT depth head,
  camera decoder. Only the student (trunk + adapter) is trained. Gradients from the depth loss
  flow *through* the frozen head into the student; head weights never change.

### Students (~20M trunk tier, all loaded through `timm`, ImageNet-pretrained)
| Student | timm model (verify exact tag) | Notes |
|---|---|---|
| TinyViT-21M | `tiny_vit_21m_512.dist_in22k_ft_in1k` | vendored official code (`student_models/TinyViT`), 22k-distilled, native 512 |
| RepViT-M2.3 | `repvit_m2_3.*` | pure CNN, re-parameterizable |
| FastViT-SA24 | `fastvit_sa24.*` | RepMixer, attention in last stage, re-parameterizable |
| EfficientViT-B2 (MIT Han Lab) | `efficientvit_b2.r288_in1k` | NOT Microsoft's `efficientvit_m*` |

- Use `timm.create_model(name, pretrained=True, features_only=True)`; take the 4 stages at
  **strides 4/8/16/32**; channels from `model.feature_info.channels()`.
- Record each checkpoint tag and its pretraining resolution in the write-up.

### Uniform rules across trunks
1. **Model input 700x700 for every student. Trunk resolution is per model** (see "Resolution"
   below): RepViT / FastViT / EfficientViT take the 700x700 image directly (`trunk_res=700`);
   TinyViT resizes it to 512x512 inside the student (`trunk_res=512`).
2. **TinyViT taps at strides 4/8/16/32** (outputs *before* each stage's downsample:
   96@128^2, 192@64^2, 384@32^2, 576@16^2), the same pyramid as the timm trunks.
3. **Freeze BatchNorm statistics** in every trunk (BN layers in eval mode, weights still train):
   micro-batches are only 4 images.
4. **Re-parameterize RepViT / FastViT before CPU latency** (`timm.utils.reparameterize_model`);
   run the poster eval on the fused model too.
5. EfficientViT linear attention: if NaNs appear under bf16, run that attention in fp32.
6. Same LR, same multiplier, same schedule for all (no per-architecture tuning).

### Adapter (identical for every student, ~9M params)
```
per view:  trunk -> 4 stage maps (C1..C4)
           stage_proj: 1x1 conv Ci -> d=256 (only trunk-specific part)
           resize to DA3 patch grid (50x50 at 700 px), sum, fuse (2x [GN-GELU-3x3 conv], residual)
           + 2-D sin/cos pos-embed + learnable view token (ref for view 0, source for others)
4 levels:  local block (attention within each view)          -> out_local:  d -> 1536
           global block (attention ACROSS all views of a scene,
                         2x2-pooled grid, residual)            -> out_global: d -> 1536
           patch tokens = concat -> 3072 wide  == DA3-GIANT backbone contract
camera:    NO camera/pose outputs; return zero camera tokens [B,S,3072] only to satisfy DA3's interface
```
**Decided:** cross-view blocks ON (`cross_view=True`), camera/pose outputs OFF (`cam_out=False`),
trunk input 700 for RepViT/FastViT/EfficientViT and 512 for TinyViT (`trunk_res`, per trunk).
No camera-token or pose loss.
- d=256, 8 heads (256 is not divisible by 6), MLP ratio 2, global_pool 2, 4 levels.
- The trunk is single-image; **all cross-view (multi-view) reasoning lives in the global blocks.**
- Camera/pose dropped: DA3's head reads only patch tokens; only `cam_dec` reads the last-level
  camera token. Pose outputs of the student are therefore meaningless; make no pose claims.

### Adapter interface (implemented, for the training / eval scripts)
Code: `student_models/da3_student.py`, `student_models/trunks.py`, `student_models/tinyvit_encoder.py`.
Check: `python scripts/distillation/test_students.py` (CPU, random weights, ~2 min).

```python
from student_models.da3_student import build_student, load_student_checkpoint
student = build_student(trunk="tinyvit_21m" | "repvit_m2_3" | "fastvit_sa24" | "efficientvit_b2",
                        teacher_dim=1536)                 # pretrained_encoder=True by default
feats, aux = student(x)            # x [B,S,3,700,700] -> 4 x (tokens [B,S,2500,3072], cam [B,S,3072] = 0)
opt = torch.optim.AdamW(student.parameters(), lr=3e-4, weight_decay=0.05, betas=(0.9, 0.99))  # one LR, no freeze
student.train()                    # trunk BatchNorm stays in eval mode automatically
student.config                     # save as ckpt["student_config"]; load_student_checkpoint() rebuilds any trunk
student.reparameterize()           # eval / latency only (fuses RepViT, FastViT); not loadable into an unfused model
student.param_counts()             # {"trunk", "adapter", "total"}
```
- `param_groups()` returns `[adapter, trunk]`; schedules per group (e.g. LambdaLR) go in that order.
- Overridable keywords: `trunk_res`, `neck_dim`, `heads`, `cross_view`, `cam_out`, `freeze_trunk_bn`,
  `antialias`, `global_pool`, `num_levels`.
- DA3 is unchanged: wrap with `DepthAnything3Net(net=student, head=..., cam_dec=..., cam_enc=...)` as before.

| trunk | timm / source | trunk_res | stage channels | trunk params | adapter |
|---|---|---|---|---|---|
| `tinyvit_21m` | official 22k->1k distill, 512 (taps before downsample, classifier dropped) | 512 | 96/192/384/576 | 20.7M | 8.9M |
| `repvit_m2_3` | `repvit_m2_3.dist_450e_in1k` | 700 | 80/160/320/640 | 22.3M | 8.9M |
| `fastvit_sa24` | `fastvit_sa24.apple_dist_in1k` | 700 | 64/128/256/512 | 20.3M | 8.8M |
| `efficientvit_b2` | `efficientvit_b2.r288_in1k` (MIT Han Lab) | 700 | 48/96/192/384 | 15.0M | 8.7M |

Trunk params are feature extractors only (no classifier). EfficientViT-B2 is ~24M with its
classifier, so it is the smallest trunk here. Adapter sizes differ only by the 1x1 input projections.

### Data
- **Camera model: pinhole-rectified (decided, locked).** All train, val *and* test frames are
  converted from ASE's Aria fisheye to an upright virtual pinhole camera before use. Nothing in
  the pipeline uses raw fisheye frames any more.
  - Script: `scripts/distillation/rectify_ase.py` (+ `rectify_ase.sbatch`), run once per scene in a
    separate conda env with `projectaria-tools`. Per frame it:
    1. resamples RGB (bilinear) and depth (nearest) onto a pinhole camera from projectaria_tools'
       official ASE RGB calibration;
    2. converts depth from distance along the ray to pinhole **Z-depth** (`z = r / ||K^-1 [u,v,1]||`),
       which is what DA3 predicts;
    3. rotates 90 deg clockwise so scenes are upright;
    4. writes per-scene ZIPs with the original member names plus new manifests (`"depth_is_z": true`).
  - **Output size: run it with `--size 700`**, so frames come out at DA3's 700x700 input directly.
    `rectify_ase.sbatch` passes `--size ${SIZE:-700}` and writes to `pinhole_upright_<SIZE>/`.
    The script skips scenes whose ZIP already exists, so never mix sizes in one folder. Use the default focal (`--focal 0` = the fisheye's
    focal length) for every scene, and record size, focal and K in the write-up.
  - **Test set too:** rectify scenes 400-429 the same way and rerun DA3-GIANT on them. The current
  - Rectification crops the wide fisheye periphery (the pinhole FOV is narrower).
- Download ASE scenes **0-399** (zip chunks 0-39, ~2.3 GB each; 0-14 already at
  `/orcd/scratch/orcd/013/radiaw/da3/datasets/ASE/raw_train_150/`) plus **400-429** for test
  (chunk 40 = 400-409 already at `raw_holdout_400/`). URLs:
  `/orcd/scratch/orcd/013/radiaw/da3/datasets/ASE/AriaSyntheticEnvironment_download_urls.json`.
  Scratch quota is fine (~84 GB used of 1 TB).
- **Filter first:** drop scenes with < 64 RGB frames (~4% of scenes; expect ~383 of 400 to remain).
- **Then split by scene, 90/10, fixed seed:** ~345 train / ~38 val. Whole scenes only.
- **Test = scenes 400-429, not filtered** (eval uses the first 20 frames per scene; all have >= 25).

### Sampling and batching
- **S** = views per sample (frames of one scene processed jointly). **B** = scenes per batch.
- **Epoch = every train scene contributes exactly 64 frames**, drawn as 16 random 4-frame windows
  (random start, random stride 3-15 frames), redrawn each epoch. 64 divides by 1, 2, 4.
  ~345 x 64 = 22,080 frames = ~2,760 steps per epoch.
- **Each step = 8 images.** Each batch picks one S in {1, 2, 4} at random and takes B = 8/S
  (all samples in a batch must share S to form one `[B, S, 3, H, W]` tensor).
- **Gradient accumulation 2:** each step = 2 micro-batches of 4 images (memory), same in both stages.
- Validation: one fixed seeded window per val scene; every 1,000 steps.

### Training: one run, 30k steps, loss switch
- **Stage A, steps 0 -> 22,500 (75%): feature loss only.** Token loss at all 4 levels in DA3
  `head.norm` space (MSE + cosine). The depth head is **not run** in training (saves memory/time).
- **Stage B, steps 22,500 -> 30,000 (25%): `1.0*feat + 1.0*SILog(depth) + 0.5*grad`** (conf dropped
  or 0.05; to confirm), depth through DA3's frozen head vs teacher depth.
- At the switch: copy `best.pt` -> `best_stageA.pt`, save `last_stageA.pt`, reset `best = inf`.
  Final `best.pt` = best fine-tuned model (the deliverable); `best_stageA.pt` = feature-only ablation.
- Model selection in both stages: val depth AbsRel vs **teacher** (head run without grad in val).
- Resume: stage is derived from the step number, so auto-resume across 6 h jobs just works.
- Proposed code:
  ```python
  p.add_argument("--stage-a-steps", type=int, default=0)        # 0 = depth losses from the start
  depth_on = step >= args.stage_a_steps
  total, L, _, _ = compute_losses(args, net, student, images, t_feats, t_out, use_depth=depth_on)
  if args.stage_a_steps and step == args.stage_a_steps:
      shutil.copy(out / "best.pt", out / "best_stageA.pt"); save(out / "last_stageA.pt"); best = float("inf")
  ```

### Optimizer / schedule (one cosine over the whole run)
| | |
|---|---|
| Optimizer | AdamW, betas (0.9, 0.99), wd 0.05, grad clip 1.0 |
| Peak LR | **3e-4 for everything** (trunk and adapter trained together, one LR) |
| Trunk freeze | **none** (decided: learn all of it together from step 0) |
| Warm-up | linear, 500 steps |
| Decay | cosine to 2% of peak over the remaining steps |
LR (trunk and adapter alike) is ~5e-5 when stage B starts (step 22.5k) and 6e-6 at the end.
Keep the 500-step warm-up: with no freeze and no lower trunk LR, it is what protects the pretrained
trunk from the random adapter's large early gradients.

### Evaluation (same scripts as now)
- `poster_eval.py` + `compare_models.py`: monocular, 700 px, first 20 frames per test scene
  (scenes 400-429, **pinhole-rectified, Z-depth GT**), per-image median scaling,
  AbsRel / RMSE / delta1, 95% CI by scene bootstrap. DA3-GIANT is re-evaluated on the same
  rectified frames.
  Also add a multi-view (S=4) eval so accuracy and the multi-view latency claim match.
- `latency_bench.py`: CPU, 8 threads, 700 px, N = 1/2/4/8/16, depth-only head.
- Report each student twice: `best_stageA.pt` (feature-only) and `best.pt` (+ depth fine-tune),
  with trunk and adapter params listed separately.

### Compute estimate (unverified; no timing test planned)
~1.0 s/step stage A, ~1.5 s/step stage B at 700 px on one L40S -> ~10 GPU-h per student,
~40 GPU-h total; ~10 h wall clock if the 4 run in parallel.

---

## Resolution: 704 vs 700 vs 512

Three numbers, three different constraints:

| Size | What | Why |
|---|---|---|
| **704x704** | ASE native RGB frame (fisheye) | dataset format; rectified to a 700x700 pinhole frame before use (`rectify_ase.py --size 700`) |
| **700x700** | what DA3 (teacher, and the frozen head) sees | DA3 uses 14-px patches; 700 = 50 x 14 -> 50x50 token grid. 704 is not a multiple of 14. DA3's InputProcessor resizes 704 -> 700. |
| **512x512** | what the student *trunk* sees | trunks downsample by 32, so their input should be a multiple of 32 (700 is not); TinyViT is pretrained at 512 with fixed attention windows |

**Decision: every student receives the same 700x700 image as DA3. Trunk resolution is per model:**

| Trunk | `trunk_res` | Stage grids |
|---|---|---|
| RepViT-M2.3, FastViT-SA24, EfficientViT-B2 | 700 (no resize) | ~175/88/44/22 (700 is not a multiple of 32, grids round up) |
| TinyViT-21M | 512 (resize 700 -> 512 inside the student) | 128/64/32/16 |

In all cases the adapter resizes the trunk's stage maps to the 50x50 grid (700 // 14), so the
student's tokens line up with the teacher's and DA3's head outputs a 700x700 depth map. Trunks do
not need a multiple of 14; only DA3's input, token grid and output do.

- Why TinyViT at 512: its native pretraining size (windows exact, stages 2-3 global as pretrained),
  no padding waste, no code changes. TinyViT can also run at 704 (`img_size=704`, but pads its
  windows: ~2x attention work in stage 2) or 700 (needs a rounding fix at
  `student_models/TinyViT/models/tiny_vit.py:491`); both were rejected.
- **Confound to report:** resolution differs between students. TinyViT's trunk sees ~27% fewer
  pixels per side (less detail, possible accuracy disadvantage) and does ~1.9x less trunk compute
  (CPU latency advantage) than the other three. State "each trunk at its chosen resolution" in the
  write-up and list each trunk's input size and pretraining size (RepViT/FastViT/EfficientViT are
  pretrained at 224-288).

---

## Open questions
- Stage B weights: confirm 1.0 / 1.0 / 0.5 and conf dropped vs 0.05.
- Exact timm tags and channel counts (build each at 512 on CPU, check 4 maps at 128/64/32/16).
- Confirm with teammates that RepViT/FastViT get this same adapter and recipe.

## To-do (implementation order)
1. ~~TinyViT taps at strides 4/8/16/32~~ (done in the adapter).
2. Generic trunk loader via timm (`--encoder-factory` / `--trunk` flag), per-trunk `trunk_res`
   default (700 for RepViT/FastViT/EfficientViT, 512 for TinyViT), BN frozen.
3. Shrink adapter (d=256, 8 heads), drop camera/pose outputs (`cam_levels="none"`).
4. `--stage-a-steps` loss switch; stage A skips the head; save `best_stageA.pt`, reset best.
5. Batch sampler: random S in {1,2,4}, 8 images/step, gradient accumulation 2.
6. Epoch sampler: 64 frames per scene per epoch (16 random windows).
7. Download ASE 0-399 + 400-429; rectify everything to pinhole at 700x700
   (`rectify_ase.py --size 700`); filter < 64 frames; 90/10 train/val split.
8. Launch the 4 students (no separate timing test; watch the first job's `sec_per_step` and
   `max_mem_gb` in `log.jsonl`, and drop to smaller micro-batches if stage B runs out of memory).
9. Re-parameterize RepViT/FastViT before latency; run poster eval + latency for all.
