#!/bin/bash
#SBATCH --job-name=fastvit_cpu
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.log

# Compare DA3's and FastViT-SA12's CPU speed. This doesn't use a GPU.
#
#     cd ~/TinyML && mkdir -p logs
#     sbatch fastvit_distill/benchmark_cpu.sbatch

set -eo pipefail

PROJ="$HOME/TinyML"
export PYTHONPATH="$PROJ/Depth-Anything-3/src"
export HF_HOME="$PROJ/hf_cache"
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
unset HF_HUB_CACHE
cd "$PROJ/fastvit_distill"

echo "job $SLURM_JOB_ID on $(hostname), started $(date)"
lscpu | grep -E "Model name|Thread\(s\) per core" || true

"$PROJ/da3-py311/bin/python" -u benchmark_cpu.py \
  --root "$PROJ/data/ase_raw" \
  --checkpoint "$PROJ/runs/sa12_10ep/best.pt" \
  --threads "$SLURM_CPUS_PER_TASK" \
  --out "$PROJ/cpu_speed"

echo "job ended $(date)"
