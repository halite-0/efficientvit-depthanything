#!/bin/bash
#SBATCH --job-name=fastvit_sa12
#SBATCH --partition=mit_normal_gpu
#SBATCH --gpus=l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.log
# wait until your earlier jobs with this name end, so two jobs never write to
# the same run. It's safe to submit this file several times.
#SBATCH --dependency=singleton

# Train FastViT-SA12 for 10 epochs. Each job continues from the last checkpoint.
#
#     cd ~/TinyML && mkdir -p logs
#     sbatch fastvit_distill/train.sbatch    # once per 6-hour job

set -eo pipefail

PROJ="$HOME/TinyML"
export PYTHONPATH="$PROJ/Depth-Anything-3/src"
export HF_HOME="$PROJ/hf_cache"
export HF_HUB_OFFLINE=1
unset HF_HUB_CACHE
cd "$PROJ/fastvit_distill"

echo "job $SLURM_JOB_ID on $(hostname), started $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# train.py stops after 330 minutes, leaving time to save before the 6-hour limit.
"$PROJ/da3-py311/bin/python" -u train.py \
  --root "$PROJ/data/ase_raw" \
  --stats "$PROJ/feature_stats.pt" \
  --out "$PROJ/runs/sa12_10ep" \
  --teacher depth-anything/DA3-GIANT \
  --student fastvit_sa12.apple_dist_in1k \
  --alpha 1 --beta 1 --lr 5e-4 \
  --batch-size 49 --micro-batch 25 \
  --epochs 10 --time-limit 330 --resume

echo "job ended $(date)"
