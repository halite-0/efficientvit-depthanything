#!/bin/bash
#SBATCH --job-name=fastvit_views_gpu
#SBATCH --partition=mit_normal_gpu
#SBATCH --gpus=l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.log

# The same view sweep as views_400_cpu.sbatch, on an L40S (bf16 encoders, fp32
# head).
#
#     cd ~/TinyML && mkdir -p logs
#     sbatch fastvit_distill/views_400_gpu.sbatch

set -eo pipefail

PROJ="$HOME/TinyML"
export PYTHONPATH="$PROJ/Depth-Anything-3/src"
export HF_HOME="$PROJ/hf_cache"
export HF_HUB_OFFLINE=1
export MPLBACKEND=Agg
unset HF_HUB_CACHE
cd "$PROJ/fastvit_distill"

echo "job $SLURM_JOB_ID on $(hostname), started $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

"$PROJ/da3-py311/bin/python" -u benchmark_views.py \
  --device cuda --views 1 2 4 8 16 --runs 10 \
  --root "$PROJ/data/ase_400_409" --scene 400 \
  --checkpoint "$PROJ/runs/sa12_10ep/best.pt" \
  --out "$PROJ/eval/400-409_views/views_gpu.json"

echo "job ended $(date)"
