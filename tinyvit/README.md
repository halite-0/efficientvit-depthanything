# TinyViT student on the standardized stage-1 recipe

TinyViT-21M distilled from DA3-GIANT with exactly the same data, loss, optimizer and schedule as the other students.
All training code is `train/` (see `train/README.md`); this folder only adds the ORCD paths.

| File | What |
|---|---|
| `paths.orcd.env` | `train/paths.env` filled in for ORCD (`cp` it, see step 2) |

The student is `train/`'s `tinyvit` entry: timm trunk `tiny_vit_21m_512.dist_in22k_ft_in1k` (20.7M, runs at 512 px inside)
+ the shared cross-view adapter (~8.9M), 29.6M in total.

## Steps (from the repo root)

1. **Data.** `DATA_ROOT` must hold the ASE scene folders `0..399`, each with `rgb/vignette<frame>.jpg` (only `rgb/` is read).
   ASE ships them as `train_chunk_<n>.zip` (scenes 10n..10n+9); extract `<scene>/rgb/` from chunks 0-39.
   On ORCD this is `/orcd/scratch/orcd/013/radiaw/da3/datasets/ASE/ase_0-399`.
2. **Paths.** `cp tinyvit/paths.orcd.env train/paths.env`
3. **TinyViT weights into the HF cache, once (login node, needs internet).**
   ```bash
   HF_HOME=$HOME/.cache/huggingface ~/.conda/envs/da3/bin/python -c "import timm; timm.create_model('tiny_vit_21m_512.dist_in22k_ft_in1k', pretrained=True)"
   ```
4. **CPU check** (no GPU). `train.test_data` reads the manifest's `root_hint` (another user's folder), so check our copy directly:
   ```bash
   PYTHONPATH=. ~/.conda/envs/da3/bin/python -c "from train.data import ASEWindows as A; ds = A('train', root='/orcd/scratch/orcd/013/radiaw/da3/datasets/ASE/ase_0-399'); print(len(ds), ds[0]['images'].shape, ds[-1]['scene'])"
   PYTHONPATH=. ~/.conda/envs/da3/bin/python -m train.test_student --student tinyvit --student-kwargs '{"pretrained_encoder": false}' --size 224
   ```
5. **GPU smoke test (~10 min):**
   ```bash
   STUDENT=tinyvit RUN_NAME=tinyvit_smoke EXTRA_ARGS="--cam-weight 0 --max-steps 200 --val-windows 8" sbatch -t 00:45:00 train/run_train.sh
   ```
6. **Train (~16 h = 3 chained 6 h jobs; resubmit the same line after each stops with exit code 3):**
   ```bash
   STUDENT=tinyvit EXTRA_ARGS="--cam-weight 0" sbatch train/run_train.sh
   ```
   Outputs go to `$OUT_ROOT/tinyvit/` (`log.jsonl`, `last.pt`, `best.pt`, `final.pt`).

## Things to know
- TinyViT's trunk sees 512 px (its pretraining size), the other students 700 px: say so when comparing.
- Camera tokens are zeros (`--cam-weight 0`): pose is not distilled, only depth through DA3's frozen head is meaningful.
