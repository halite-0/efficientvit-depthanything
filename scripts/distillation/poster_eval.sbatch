#!/bin/bash
#SBATCH --job-name=poster_eval
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=results/slurm/%x-%j.out
#SBATCH --error=results/slurm/%x-%j.err
#
# Poster eval on held-out ASE scenes 400-409: first 20 frames each, monocular,
# DA3-GIANT vs TinyViT student -> results/poster-eval/
# Default: RAW ASE frames as-is (704x704 fisheye, as stored) resized to 700x700; GT = raw ASE
# depth (ray distance, mm), no rectification, no ray->Z conversion.
#   sbatch scripts/distillation/poster_eval.sbatch
#   CKPT=results/distill/tinyvit_pinhole/best.pt NAME=tinyvit_pinhole sbatch ...  # other checkpoint
#   RECTIFY=1 sbatch ...   # optional: rectified 700x700 upright pinhole + Z-depth instead

source "$HOME/.bashrc"
module load miniforge
set -euo pipefail
REPO=/home/radiaw/Desktop/tinyml/efficientvit-depthanything
cd "$REPO"
export PYTHONPATH="$REPO/scripts/distillation:$REPO:$REPO/Depth-Anything-3/src:${PYTHONPATH:-}"
export DA3_LOG_LEVEL=WARN

ASE="${ASE:-/orcd/scratch/orcd/013/radiaw/da3/datasets/ASE/raw_holdout_400}"
CKPT="${CKPT:-results/distill/tinyvit_da3giant/best.pt}"   # trained on raw fisheye frames
NAME="${NAME:-tinyvit}"
FRAMES="${FRAMES:-20}"
OUTDIR="${OUTDIR:-results/poster-eval}"
RECTIFY="${RECTIFY:-0}"
MAN=data/distillation/ase_holdout400
mkdir -p results/slurm
conda activate da3

# 1) index + manifest (once)
if [[ ! -f "$MAN/test.jsonl" ]]; then
  python -u scripts/distillation/index_ase.py --data-root "$ASE" --output results/ase_scene_index_400.json
  python -u scripts/distillation/ase_zip_dataset.py --index-json results/ase_scene_index_400.json \
    --zip-root "$ASE" --out-dir "$MAN" --single-split test --min-frames 1
fi
EVAL_MAN="$MAN/test.jsonl"

# optional rectification (off by default)
if [[ "$RECTIFY" == "1" ]]; then
  if [[ ! -f "${MAN}_pinhole/test.jsonl" ]]; then
    conda activate "${ARIA_ENV:-aria}"
    python -u scripts/distillation/rectify_ase.py --manifests "$MAN" --splits test \
      --size 700 --first-frames "$FRAMES" --out-root "$ASE/pinhole700" \
      --out-manifests "${MAN}_pinhole" --workers "${SLURM_CPUS_PER_TASK:-8}"
    conda activate da3
  fi
  EVAL_MAN="${MAN}_pinhole/test.jsonl"
fi

# 2) monocular 700x700 eval + per-image PNGs
nvidia-smi --query-gpu=name,memory.total --format=csv
python -u scripts/distillation/poster_eval.py --checkpoint "$CKPT" \
  --manifest "$EVAL_MAN" --frames "$FRAMES" --res 700 --out "$OUTDIR" --name "$NAME"

# 3) score every model folder under $OUTDIR/depth on the same 200 frames
python -u scripts/distillation/compare_models.py --root "$OUTDIR" --ref "$NAME"
echo "200 viewable images: $OUTDIR/vis/$NAME/   ($(ls "$OUTDIR/vis/$NAME" | wc -l) files)"
