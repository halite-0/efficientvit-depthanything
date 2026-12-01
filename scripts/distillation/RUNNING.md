# Online distillation: DA3-GIANT backbone → TinyViT-21M

## Files

New or rewritten files to copy to the cluster. Paths are relative to the repo root.

| File | What |
|---|---|
| `student_models/da3_student.py` | **Rewritten.** Drop-in DA3 backbone. Outputs 4×(`[B,S,P,2E]` tokens, `[B,S,2E]` cam token), same as DinoV2. |
| `scripts/distillation/ase_zip_dataset.py` | Adds `ASEMultiViewDataset`, which samples random overlapping multi-view windows, applies DA3's exact preprocessing and can load GT depth. |
| `scripts/distillation/kd_utils.py` | Teacher hook, losses, metrics |
| `scripts/distillation/distill.py` | **Training.** Online teacher, auto-resume |
| `scripts/distillation/evaluate.py` | Student vs DA3-GIANT (and ASE GT) metrics, visualisations, standalone export |
| `scripts/distillation/standalone.py`, `predict_depth.py` | CPU inference without loading the giant backbone |
| `scripts/distillation/benchmark_cpu.py`, `cpu_benchmark.sbatch` | CPU latency: teacher vs student, split into backbone and head time |
| `scripts/distillation/selftest_cpu.py` | 1-minute CPU interface test with a random-init da3-small. No downloads needed. |
| `scripts/distillation/gpu_distillation.sbatch` | **Rewritten.** Has smoke, train and eval modes. |

These files are superseded by the ones above. They no longer match the student API, so don't use them: `train_student.py`, `train_phase_a.py`, `integrate_and_eval.py`, `benchmark_student.py`, `extract_teacher.py`, `da3_common.py`, `da3_teacher.py`.

## One-time setup (login node)

```bash
cd ~/Desktop/tinyml/efficientvit-depthanything
conda activate da3
export PYTHONPATH="$PWD/scripts/distillation:$PWD:$PWD/Depth-Anything-3/src:$PYTHONPATH"

# pre-download weights (compute nodes may not have internet)
python -c "from huggingface_hub import snapshot_download as s; s('depth-anything/DA3-GIANT')"
python -c "from student_models.tinyvit_encoder import build_tinyvit_encoder as b; b(True)"

# (optional) regenerate manifests so they carry the full frame list ("all_frames").
# Old manifests still work: the dataset fills the list in from the ZIPs at start-up.
python scripts/distillation/ase_zip_dataset.py --index-json results/ase_scene_index.json \
  --zip-root /orcd/scratch/orcd/013/radiaw/da3/datasets/ASE/raw_train_150 \
  --out-dir data/distillation/ase_manifests

# interface test on CPU (~1 min)
DA3_LOG_LEVEL=WARN python scripts/distillation/selftest_cpu.py --manifest data/distillation/ase_manifests/val.jsonl
```

## Run

```bash
mkdir -p results/slurm
MODE=smoke sbatch scripts/distillation/gpu_distillation.sbatch   # ~10-15 min: selftest + 30 steps + mini eval
sbatch scripts/distillation/gpu_distillation.sbatch              # full run; resubmit if it times out
MODE=eval sbatch scripts/distillation/gpu_distillation.sbatch    # re-run eval on best.pt
sbatch scripts/distillation/cpu_benchmark.sbatch                 # after eval exported the standalone model
```

You can override these settings with environment variables: `STEPS`, `VIEWS`, `BATCH`, `RES`, `OUT`, `MANIFESTS`. For example, if you hit OOM, try `VIEWS=4 BATCH=1`.

## What to look at

- `results/distill/tinyvit_da3giant/log.jsonl` has the training losses, plus a `VAL` line every 1000 steps. That line includes `abs_rel` and `delta1` for student depth vs teacher depth, and `rot_err_deg`.
- `results/distill/tinyvit_da3giant/eval_test/summary.md` has the test-split comparison at 1, 4 and 8 views:
  - `s_vs_t_*` is how closely the student reproduces DA3-GIANT.
  - `teacher_vs_gt_*` and `student_vs_gt_*` compare each model against ASE ground truth, after median scaling.
- `eval_test/vis_v4/*.png` shows one row per view: RGB | DA3-GIANT | student | GT | error.
- `results/benchmarks/cpu_benchmark.jsonl` has `median_ms`, `backbone_ms` and `head_ms` for each model.

## Caveats

- **Reference view.** Teacher and student both use `ref_view_strategy="first"`, so view 0 is the reference. DA3's default `saddle_balanced` picks the reference from DINO features, and the student can't reproduce that.
- **ASE GT.** ASE frames are fisheye/vignetted and DA3 was trained on pinhole images. `--depth-scale 1000` assumes the PNGs store millimetres, but the median-scaled metrics don't depend on that. Treat `*_vs_gt` as a sanity check. Student vs teacher is the main distillation metric.
- **The DA3-GIANT head stays.** It is a 3072-d DualDPT head. Once the backbone is tiny, the head will probably dominate CPU time; check `head_ms` in the benchmark. If it does, the next step is to distill into a smaller head too, for example the da3-small/base DualDPT.
