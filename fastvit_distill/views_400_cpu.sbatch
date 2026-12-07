#!/bin/bash
#SBATCH --job-name=fastvit_views_cpu
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.log

# Time DA3-GIANT and the final FastViT-SA12 on scene 400 with 1, 2, 4, 8 and 16
# views (its first 16 frames, raw fisheye 700x700 crops), like the RepViT
# branch's view sweep. fp32 on 8 CPU threads. Results are saved after the run,
# so if it times out, rerun with fewer views (for example --views 1 2 4 8).
#
#     cd ~/TinyML && mkdir -p logs
#     sbatch fastvit_distill/views_400_cpu.sbatch

set -eo pipefail

PROJ="$HOME/TinyML"
# the team compares CPU speed with 8 threads. Keep --cpus-per-task the same.
THREADS=8
export PYTHONPATH="$PROJ/Depth-Anything-3/src"
export HF_HOME="$PROJ/hf_cache"
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"
export MPLBACKEND=Agg
unset HF_HUB_CACHE
cd "$PROJ/fastvit_distill"

echo "job $SLURM_JOB_ID on $(hostname), started $(date)"
lscpu | grep -E "Model name|Thread\(s\) per core" || true

"$PROJ/da3-py311/bin/python" -u benchmark_views.py \
  --device cpu --threads "$THREADS" --views 1 2 4 8 16 \
  --root "$PROJ/data/ase_400_409" --scene 400 \
  --checkpoint "$PROJ/runs/sa12_10ep/best.pt" \
  --out "$PROJ/eval/400-409_views/views_cpu.json"

echo "job ended $(date)"
