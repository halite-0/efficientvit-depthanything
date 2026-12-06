# Student adapter: plug-in replacement for DA3's encoder

This folder builds the **student** that replaces Depth Anything 3's DINOv2 encoder during
distillation. A student is **trunk + adapter**:

- **Trunk:** an ImageNet-pretrained single-image backbone (TinyViT, RepViT, FastViT or EfficientViT).
- **Adapter:** turns the trunk's features into exactly the tokens DA3-GIANT's encoder outputs, and
  adds cross-view attention so the student works on multi-view input.

DA3's depth head stays frozen and unchanged; it runs on the student's tokens instead of DINOv2's.
All four trunks share one adapter design and one interface, so training and eval scripts never need
to know which trunk is inside.

```python
from student_models.da3_student import build_student
student = build_student(trunk="fastvit_sa24", teacher_dim=1536)
```

Files:

| File | What |
|---|---|
| `da3_student.py` | the adapter (`DA3TinyViTStudent`), `build_student`, `load_student_checkpoint` |
| `trunks.py` | trunk registry `TRUNKS` (name -> weights + input size) and the timm wrapper |
| `tinyvit_encoder.py` | TinyViT wrapper (vendored official code in `TinyViT/`) |
| `../scripts/distillation/test_students.py` | CPU self-test for all trunks |

---

## Architecture

```
x [B, S, 3, 700, 700]              B scenes, S views per scene (DA3 input, 700 = 50 x 14-px patches)
 │
 │  per view, independently (views are flattened into the batch)
 ├─ resize to trunk_res (512 for TinyViT; 700 = no resize for the others)
 ├─ TRUNK ──► 4 stage maps at strides 4 / 8 / 16 / 32, channels C1..C4
 ├─ stage_proj: 1x1 conv Ci -> d (=256), one per stage      ◄─ the only trunk-specific layers
 ├─ resize all 4 to DA3's patch grid (50 x 50) and sum
 ├─ fuse: 2 x [GroupNorm -> GELU -> 3x3 conv], residual
 ├─ + 2-D sin/cos position embedding
 └─ + learnable view token (reference token for view 0, source token for views 1..S-1, as in DA3)
 │
 │  4 levels, each:
 ├─ local block   transformer block over one view's 2,500 tokens     ──► out_local:  LN + Linear d -> 1536
 ├─ global block  transformer block over ALL S views of a scene,     ──► out_global: LN + Linear d -> 1536
 │                on a 2x2-pooled grid (S x 625 tokens); its update
 │                is upsampled back and added (residual)
 │                        patch tokens = concat(local, global) = 3072 wide
 │
 ▼
4 x (patch_tokens [B, S, 2500, 3072], camera_token [B, S, 3072])     == DA3-GIANT encoder output
 │
 └─► DA3's frozen DualDPT depth head ──► depth [B, S, 700, 700]
```

**Where multi-view happens:** the trunk only ever sees one image. Views exchange information
only in the 4 global blocks: one scene's views are joined into one token sequence, so a patch in
view 2 can attend to matching regions in views 1, 3, 4. Scenes in a batch never mix. With S=1 the
global blocks just act as extra attention within the one image.

**Local / global halves:** DA3-GIANT's encoder outputs 3,072-wide tokens: a 1,536 "local" half
(within-view features) and a 1,536 "global" half (after cross-view attention). The student
reproduces both: `out_local` reads the tokens before each global block, `out_global` after.

**Camera tokens:** the plan drops camera/pose (`cam_out=False`). DA3's depth head reads only the
patch tokens, so the student returns zero camera tokens just to keep DA3's
`(tokens, camera_token)` format; DA3's pose outputs are then meaningless. The learnable view
tokens still exist inside the adapter (they mark the reference view in attention).

### Default sizes

| Setting | Value |
|---|---|
| neck width `d` | 256 |
| attention heads | 8 (head dim 32), MLP ratio 2 |
| levels | 4 (each: 1 local + 1 global block) |
| global pooling | 2x2 (50x50 -> 25x25 per view) |
| output width | 2 x 1536 = 3072 (DA3-GIANT) |

### Trunks

| `trunk=` | Weights | `trunk_res` | Stage channels | Trunk | Adapter | Total |
|---|---|---|---|---|---|---|
| `tinyvit_21m` | official TinyViT 22k->1k distilled, 512 | 512 | 96/192/384/576 | 20.7M | 8.9M | 29.6M |
| `repvit_m2_3` | timm `repvit_m2_3.dist_450e_in1k` | 700 | 80/160/320/640 | 22.3M | 8.9M | 31.2M |
| `fastvit_sa24` | timm `fastvit_sa24.apple_dist_in1k` | 700 | 64/128/256/512 | 20.3M | 8.8M | 29.1M |
| `efficientvit_b2` | timm `efficientvit_b2.r288_in1k` (MIT Han Lab) | 700 | 48/96/192/384 | 15.0M | 8.7M | 23.7M |

- Trunk counts are feature extractors only, with no ImageNet classifier. EfficientViT-B2 is ~24M
  *with* its classifier, so it is the smallest trunk here.
- Adapter sizes differ only through the 1x1 `stage_proj` input layers.
- DA3's depth head (~35M in depth-only mode) is not included: it is shared and frozen.
- Parameter count does not depend on input size; compute and memory do.

### Why these choices

- **Trunk resolution:** TinyViT runs at 512, its pretraining size: fixed attention windows, no padding
  waste, and it crashes at exactly 700. The others take 700 directly. This is a known confound (TinyViT's
  trunk sees ~27% fewer pixels per side but does ~1.9x less trunk compute); report it.
- **TinyViT taps:** read before each stage's downsample (strides 4/8/16/32), the same pyramid timm
  gives the other trunks. The original run tapped after (8/16/32/32).
- **Frozen BatchNorm:** micro-batches are ~4 images, too few for BatchNorm statistics.
- **Antialiased resizing:** shrinking stride-4 maps (e.g. 175 -> 50) with plain bilinear skips pixels.
- All of these are flags; see "Options".

---

## Usage

### Build

```python
import torch
from student_models.da3_student import build_student

student = build_student(trunk="tinyvit_21m", teacher_dim=1536)   # downloads pretrained trunk weights
# pretrained_encoder=False for random init (tests)
```

### Plug into DA3

```python
from depth_anything_3.model.da3 import DepthAnything3Net
net = DepthAnything3Net(net=student, head=teacher.head, cam_dec=teacher.cam_dec, cam_enc=teacher.cam_enc)
out = net(x, None, None, [], False, False, "first")    # out.depth [B, S, 700, 700]
```

The forward signature matches DA3's backbone, `student(x, cam_token=None, export_feat_layers=None, ...)`,
and returns `(feats, aux)`:

- `feats` is 4 x `(tokens [B,S,P,3072], cam [B,S,3072])`, with `P = (H//14) * (W//14)`.
- Any input that is a multiple of 14 works, e.g. 504 gives a 36x36 grid. The trunk input stays `trunk_res`.

### Train

```python
opt = torch.optim.AdamW(student.parameters(), lr=3e-4, weight_decay=0.05, betas=(0.9, 0.99))
student.train()            # trunk BatchNorm layers stay in eval mode automatically
```

- The plan trains trunk and adapter **together at one learning rate, with no trunk freeze**. Keep the
  LR warm-up: it is what protects the pretrained trunk from the random adapter's early gradients.
- If you want separate rates later, `student.param_groups(lr, trunk_mult=0.2)` returns
  `[adapter group, trunk group]` (default `trunk_mult=1.0` = one LR). Per-group schedules
  (e.g. `LambdaLR(opt, [f_adapter, f_trunk])`) go in that order.
- The trunk is always `student.encoder`.

### Save / load

```python
torch.save({"student": student.state_dict(), "student_config": student.config}, path)

from student_models.da3_student import load_student_checkpoint
student, ckpt = load_student_checkpoint(path)      # rebuilds the right trunk from the config
```

`student.config` records the trunk name and every adapter setting. Checkpoints from the original
TinyViT run, which have no `trunk` key, still load as before.

### Eval and latency

```python
student.eval()
student.reparameterize()   # RepViT / FastViT: fuse training branches (same outputs, faster); no-op otherwise
student.param_counts()     # {"trunk": ..., "adapter": ..., "total": ...}
```

Always call `reparameterize()` before CPU latency, or RepViT/FastViT are timed in their slower
training form. Do it after loading weights: a fused model can't be trained or loaded into an
unfused one.

### Options

Keywords to `build_student(...)`; anything not given uses the plan defaults.

| Keyword | Default (by trunk name) | Meaning |
|---|---|---|
| `trunk_res` | per trunk (512 / 700) | trunk input size |
| `neck_dim`, `heads` | 256, 8 | adapter width; `neck_dim` must divide by `heads` and by 32 (GroupNorm) |
| `cross_view` | True | global (cross-view) blocks; False = per-view only |
| `cam_out` | False | True = real camera-token outputs for DA3's camera decoder (+~9.5M) |
| `freeze_trunk_bn` | True | keep trunk BatchNorm in eval mode during training |
| `antialias` | True | antialiased resizing when shrinking |
| `global_pool`, `num_levels`, `mlp_ratio` | 2, 4, 2.0 | |

Without `trunk=`, `build_student()` builds the original TinyViT student: neck 384, 6 heads, camera
outputs, old taps, no BN freeze. That keeps old scripts and checkpoints working.

### Self-test

```bash
python scripts/distillation/test_students.py            # all trunks, CPU, random weights, ~2 min
```

It checks:

- the DA3 output format at 700x700;
- cross-view mixing within a scene only;
- frozen BatchNorm;
- that the parameter groups cover every parameter once;
- that a config round trip and `reparameterize()` leave outputs unchanged;
- that the original checkpoint still loads.

---

## Adding a trunk

Add one entry to `TRUNKS` in `trunks.py`:

```python
"convnext_tiny": dict(timm="convnext_tiny.fb_in1k", res=700),
```

Any timm model that supports `features_only` with 4 stages at strides 4/8/16/32 works unchanged.
`TimmTrunk` checks the strides. For a non-timm model, give a `factory="module:function"` that
returns a module with `out_channels` (4 ints) and `forward(x [N,3,R,R]) -> list of 4 [N,C,h,w]`.
Then add it to the self-test run.

## Caveats

- Not yet trained with this adapter configuration. Only shapes and wiring are verified, on CPU
  with random weights.
- Pose is not distilled (`cam_out=False`); make no pose claims.
- Trunk resolution differs (TinyViT 512, others 700), and so does pretraining: TinyViT is
  ImageNet-22k distilled at 512; the others are ImageNet-1k at 224-288. Report both.
- Under bf16, watch EfficientViT's linear attention for NaNs; run it in fp32 if they appear.
