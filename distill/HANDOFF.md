# Handoff: DA3 -> RepViT distillation (stage 1 code is written; nothing has run on the server yet)

Goal: replace Depth Anything 3's image encoder (DINOv2 ViT-L backbone) with a RepViT student, following
EfficientViT-SAM (arXiv 2402.05008): stage 1 = L2 distillation of the teacher's encoder features; stage 2 =
end-to-end with the DPT depth head attached (NOT written yet). End goal: efficient CPU inference. Training data:
Aria Synthetic Environments (ASE), all 100 scenes, no validation split for now.
Do NOT edit the vendored `Depth-Anything-3/`. Do not do latency profiling in this task.

## Code (all in `distill/`, run from the repo root)
- `sizing.py`   `fit_size` = largest multiple of 14 <= frame (704 -> 700; never upsamples); `resolve_bucket` clamps requests.
- `data.py`     ASE frames (numeric scene dirs only, every Nth frame), buckets, token-budget batch sampler (resumable).
- `models.py`   `load_da3`, `teacher_features`, `RepViTStudent` (timm RepViT + adapter), `depth_agreement`, `reparameterize()`.
- `train_stage1.py`  training loop; `run_stage1.sh` Slurm script; `test_distill.py` sanity tests; `requirements.txt`.

## Verified locally (Mac, CPU, RANDOM-weight DA3-small teacher, synthetic frames) -- `python -m distill.test_distill` passes
sizing rules; ASE-style data pipeline + bucket sampler + resume determinism; teacher backbone wrapped in the
student interface leaves net output unchanged; student output shapes match teacher feats exactly; student plugs
into the frozen DA3 net end to end; loss drops when overfitting 4 images (8.8 -> 1.5 in 120 steps); training
script runs and resumes from last.pt; `reparameterize()` changes outputs by ~1e-6.
## NOT verified (do these first on the server)
1. Real DA3-LARGE weights (all tests used random weights; the depth-agreement numbers in them are meaningless).
2. CUDA / bf16 path, multi-worker dataloading, memory at the top bucket, `--tokens-per-batch` tuning (default 20000 is a guess).
3. The ASE frames: whether they are fisheye-distorted (name is `vignette*.jpg`); look at a few images before long runs.
4. Teacher feature sanity at 700x700 (2500 tokens, ~8% above DA3's largest trained shape of 2304 tokens = 896x504).
   Compare teacher features at 700 vs 672x672; if 700 looks unreliable, make 672x672 the top bucket.
5. Weights offline: compute nodes may have no internet. On the login node, cache DA3-LARGE (HF) and the timm RepViT
   pretrained weights first (`python -c` calling `DepthAnything3.from_pretrained(...)` and `timm.create_model(..., pretrained=True)`).

## Facts about DA3 (verified from source)
- Backbone call: `backbone(x[B,S,3,H,W], cam_token=None, export_feat_layers=[], ref_view_strategy=...) -> (feats, aux)`;
  `feats` = 4 pairs (patch_tokens[B,S,N,2048], cam_token[B,S,2048]), N=(H/14)*(W/14), cls token already removed;
  the DPT head reads patch tokens of all 4 layers; the camera head reads feats[-1][1]. Student = same interface.
- Global (cross-view) attention exists from block 8 on, so a per-image student is a MONOCULAR approximation: teacher
  targets are computed with 1 view per scene. Multi-view consistency loss at inference is a known, unmeasured limitation.
- Call `net = api.model` directly under your own autocast; DA3's `api.forward` calls `torch.cuda.is_bf16_supported()`.
- DA3 paper sec 3.4: trained at 504x504 (+7 other shapes up to 896x504), 2-18 views, batch size set to keep tokens/step constant.

## ASE facts (verified on the server)
- `/home/joycequ/dataset/aria/<0..99>/` + one non-scene json. Per scene: `rgb/vignetteNNNNNNN.jpg`, `depth/depthNNNNNNN.png`,
  `trajectory.csv` (device poses, no intrinsics). Frames are 704x704 RGB; 350-1766 frames per scene (3 scenes seen).
- Depth is uint16 PNG (probably mm); 65535 appears as max and is almost certainly an invalid sentinel (mask it, and 0).
  Not needed for stage 1. Ray-distance vs z-depth unverified.

## Resolution policy (decided with the user)
Maximize size without upsampling: top bucket = `max` (=700x700 for 704 frames). Mix with 504x504 (DA3 base), 672x672
(teacher's token ceiling) and native-scale crops `c700x504`, `c504x700` (aspect variety, zero resampling). Batch size
per bucket keeps tokens/step ~constant. Bucket requests larger than the frame are clamped, not upsampled.

## Next steps
1. Env on the server: Python 3.9-3.13 (the old env was 3.6), torch from default PyPI, `pip install -r distill/requirements.txt`.
2. Run `python -m distill.test_distill` on a GPU node; then overfit test with the REAL teacher:
   `python -m distill.train_stage1 --data-root ... --out runs/overfit --overfit 16 --steps 300 --buckets 504x504 --loss rel`
   (feature loss should go near zero).
3. Look at `[teacher feature variance per layer]` printed at startup; if layers differ by orders of magnitude, use `--loss rel`.
4. Submit `distill/run_stage1.sh` (from repo root, `mkdir -p distill/logs` first). Resubmit to resume after time limits.
5. Write stage 2 (attach DA3 head, L1 + depth-gradient loss vs teacher depth; mask invalid depth if GT is used).
6. Final report must say clearly that depth-agreement numbers are on TRAINING images, not held out.
