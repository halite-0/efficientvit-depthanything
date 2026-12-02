#!/bin/bash
#SBATCH --job-name=fastvit_400_raw
#SBATCH --partition=mit_normal_gpu
#SBATCH --gpus=l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.log

# Measure the final FastViT-SA12's accuracy on ASE scenes 400-409 the way the
# RepViT branch does: center-cropped raw fisheye frames and raw ray-distance
# depth, with per-image median scaling. Same 200 images (first 20 frames of each
# scene). The student was trained on pinhole images, so these frames are new to
# it. Speed doesn't change, so this only measures accuracy.
#
#     cd ~/TinyML && mkdir -p logs
#     sbatch fastvit_distill/test_400_409_raw.sbatch

set -eo pipefail

PROJ="$HOME/TinyML"
OUT="$PROJ/eval/400-409_raw"
PYTHON="$PROJ/da3-py311/bin/python"
export PYTHONPATH="$PROJ/Depth-Anything-3/src"
export HF_HOME="$PROJ/hf_cache"
export HF_HUB_OFFLINE=1
unset HF_HUB_CACHE
cd "$PROJ/fastvit_distill"

echo "job $SLURM_JOB_ID on $(hostname), started $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

"$PYTHON" -u evaluate.py \
  --root "$PROJ/data/ase_400_409" --scenes 400-409 --split all \
  --frames first --max-frames 20 --raw-fisheye \
  --label "ASE 400-409 (raw fisheye)" \
  --checkpoint "$PROJ/runs/sa12_10ep/best.pt" \
  --out "$OUT"

"$PYTHON" -u make_figures.py --eval "$OUT"

echo "job ended $(date)"
