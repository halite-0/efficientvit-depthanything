#!/bin/bash
#SBATCH --job-name=fastvit_400_cpu
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.log

# Measure the final FastViT-SA12's CPU speed on 10 of the 200 test images (the
# first 20 frames of ASE scenes 400-409). This doesn't use a GPU. Accuracy is
# measured in the GPU job.
#
#     cd ~/TinyML && mkdir -p logs
#     sbatch fastvit_distill/test_400_409_cpu.sbatch

set -eo pipefail

PROJ="$HOME/TinyML"
# the team compares CPU speed with 8 threads. Keep --cpus-per-task the same.
THREADS=8
export PYTHONPATH="$PROJ/Depth-Anything-3/src"
export HF_HOME="$PROJ/hf_cache"
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"
unset HF_HUB_CACHE
cd "$PROJ/fastvit_distill"

echo "job $SLURM_JOB_ID on $(hostname), started $(date)"
lscpu | grep -E "Model name|Thread\(s\) per core" || true

"$PROJ/da3-py311/bin/python" -u benchmark_speed.py \
  --device cpu --threads "$THREADS" --batch-sizes 1 --num-images 10 \
  --root "$PROJ/data/ase_400_409" --scenes 400-409 --frames first --max-frames 20 \
  --checkpoint "$PROJ/runs/sa12_10ep/best.pt" \
  --out "$PROJ/eval/400-409/speed_cpu.json"

echo "job ended $(date)"
