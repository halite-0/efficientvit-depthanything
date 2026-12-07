# Student adapter: trunk + cross-view adapter

A student replaces DA3's DINOv2 backbone during distillation. It is a **trunk** (an ImageNet-pretrained single-image backbone from timm) plus an **adapter** that turns the trunk's features into the tokens DA3-GIANT's backbone outputs and lets the views of a scene exchange information. DA3's depth head stays frozen and runs on the student's tokens. All four trunks share one adapter and one interface, so training and evaluation never need to know which trunk is inside. (Design and code adapted from PR #1, `adapter-plugin`.)

```python
from train.adapter import build_student
student = build_student("fastvit_sa24", teacher_dim=1536)      # teacher_dim = 1536 for DA3-GIANT
feats, aux = student(x)        # x [B,S,3,700,700] -> 4 x (tokens [B,S,2500,3072], camera token [B,S,3072] = 0)
```

## Architecture
```
x [B, S, 3, 700, 700]      B scenes, S views per scene
 |  per view, independently (views are flattened into the batch)
 |- resize to trunk_res (512 for TinyViT; 700 = no resize for the others)
 |- TRUNK -> 4 stage maps at strides 4/8/16/32, channels C1..C4
 |- 1x1 conv Ci -> 256 per stage (the only trunk-specific layers), resize to the 50x50 patch grid, sum
 |- fuse: 2 x [GroupNorm -> GELU -> 3x3 conv], residual;  + 2-D sin/cos position embedding
 |- + a learnable view token per view (reference token for view 0, source token for the others, as in DA3)
 |  4 levels, each:
 |- local block   transformer block over one view's 2,500 tokens        -> out_local:  LN + Linear 256 -> 1536
 |- global block  transformer block over ALL S views of a scene on a    -> out_global: LN + Linear 256 -> 1536
 |                2x2-pooled grid (S x 626 tokens); update upsampled back and added (residual)
 v  patch tokens = concat(local, global) = 3072 wide
4 x (patch tokens [B,S,2500,3072], camera token [B,S,3072])  == DA3-GIANT backbone output
```
- Views exchange information only in the 4 global blocks; scenes in a batch never mix. With S=1 the global blocks just attend within that one image.
- The local half is the tokens before each global block, the global half after it (DA3's backbone outputs both).
- Camera tokens are zeros by default (`cam_out=False`): DA3's depth head never reads them. Pose outputs are meaningless.
- Defaults (`PLAN_DEFAULTS` in `student.py`): width 256, 8 heads, MLP ratio 2, 4 levels, 2x2 pooling, cross-view on, trunk BatchNorm frozen, antialiased resizing.

## Trunks (`trunks.py`)
| `trunk=` | timm weights | `trunk_res` | Stage channels | Trunk | Adapter | Total |
|---|---|---|---|---|---|---|
| `tinyvit_21m` | `tiny_vit_21m_512.dist_in22k_ft_in1k` | 512 | 96/192/384/576 | 20.7M | ~8.9M | ~29.6M |
| `repvit_m2_3` | `repvit_m2_3.dist_450e_in1k` | 700 | 80/160/320/640 | 22.4M | 8.9M | 31.3M |
| `fastvit_sa24` | `fastvit_sa24.apple_dist_in1k` | 700 | 64/128/256/512 | 20.4M | 8.8M | 29.2M |
| `efficientvit_b2` | `efficientvit_b2.r288_in1k` (MIT Han Lab) | 700 | 48/96/192/384 | 15.0M | 8.7M | 23.7M |

Trunk counts exclude the classifier. DA3's depth head (~35M) is shared and frozen. TinyViT runs at 512 (its pretraining size) and the others at 700, so the TinyViT trunk sees fewer pixels; report this when comparing. A new trunk that timm supports with `features_only` at strides 4/8/16/32 is one line in `TRUNKS`; any other model needs `factory="package.module:function"` returning a module with `out_channels` and `forward(x [N,3,R,R]) -> list of 4 maps`.

## Using it
- **Train:** one learning rate for trunk and adapter (`student.parameters()`); `student.train()` keeps the trunk BatchNorm in eval mode. `student.param_groups(lr, trunk_mult=0.2)` gives `[adapter, trunk]` groups if you want a lower trunk rate.
- **Save / load:** checkpoints store `student_config` (`student.config`); `load_student_checkpoint(path)` rebuilds the right trunk from it.
- **Eval / latency:** `student.eval(); student.reparameterize()` fuses RepViT / FastViT branches (same outputs, faster; a fused model cannot be trained or loaded into an unfused one). `student.param_counts()` -> `{"trunk", "adapter", "total"}`.
- **Options** (keywords to `build_student`): `trunk_res`, `neck_dim` (divisible by `heads` and 32), `heads`, `cross_view`, `cam_out` (True = real camera tokens, +~9.5M), `freeze_trunk_bn`, `antialias`, `global_pool`, `num_levels`, `mlp_ratio`, `pretrained_encoder` (False = random trunk, for tests).
- **CPU checks:** the adapter resizes its input to `trunk_res`, so pass a small `trunk_res` (e.g. 224; TinyViT needs 512) to keep CPU tests fast.

## Caveats
- Under bf16, watch EfficientViT's linear attention for NaNs; run it in fp32 if they appear.
- Pretraining differs: TinyViT is ImageNet-22k distilled at 512; the others are ImageNet-1k at 224-288.
