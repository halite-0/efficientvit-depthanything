#!/bin/bash
#SBATCH --job-name=fastvit_400_gpu
#SBATCH --partition=mit_normal_gpu
#SBATCH --gpus=l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.log

# Measure the final FastViT-SA12's accuracy and GPU speed on ASE scenes 400-409,
# using the first 20 frames of each scene (200 images), as the team agreed.
#
#     cd ~/TinyML && mkdir -p logs
#     sbatch fastvit_distill/test_400_409_gpu.sbatch

set -eo pipefail

PROJ="$HOME/TinyML"
DATA="$PROJ/data/ase_400_409"
CHECKPOINT="$PROJ/runs/sa12_10ep/best.pt"
OUT="$PROJ/eval/400-409"
PYTHON="$PROJ/da3-py311/bin/python"
export PYTHONPATH="$PROJ/Depth-Anything-3/src"
export HF_HOME="$PROJ/hf_cache"
export HF_HUB_OFFLINE=1
unset HF_HUB_CACHE
cd "$PROJ/fastvit_distill"

echo "job $SLURM_JOB_ID on $(hostname), started $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

echo "== Accuracy =="
"$PYTHON" -u evaluate.py \
  --root "$DATA" --scenes 400-409 --split all --label "ASE 400-409" \
  --frames first --max-frames 20 \
  --checkpoint "$CHECKPOINT" \
  --out "$OUT"

echo "== GPU speed =="
"$PYTHON" -u benchmark_speed.py \
  --device cuda --batch-sizes 1 49 --num-images 49 \
  --root "$DATA" --scenes 400-409 --frames first --max-frames 20 \
  --checkpoint "$CHECKPOINT" \
  --out "$OUT/speed_gpu.json"

echo "job ended $(date)"
