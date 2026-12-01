#!/bin/bash
#SBATCH --job-name=da3_cpu_bench
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=results/slurm/%x-%j.out
#SBATCH --error=results/slurm/%x-%j.err
#
# CPU latency of DA3-GIANT vs the distilled TinyViT-DA3 (same DA3 head), same input.
#   sbatch scripts/distillation/cpu_benchmark.sbatch
# Results: results/benchmarks/cpu_benchmark.jsonl

source "$HOME/.bashrc"
set -euo pipefail
REPO=/home/radiaw/Desktop/tinyml/efficientvit-depthanything
cd "$REPO"
conda activate da3
export PYTHONPATH="$REPO/scripts/distillation:$REPO:$REPO/Depth-Anything-3/src:${PYTHONPATH:-}"
export DA3_LOG_LEVEL=WARN
THREADS="${SLURM_CPUS_PER_TASK:-16}"
export OMP_NUM_THREADS="$THREADS"
MODEL="${MODEL:-results/distill/tinyvit_da3giant/tinyvit_da3_standalone.pt}"

for V in 1 4; do
  python -u scripts/distillation/benchmark_cpu.py --which student --model "$MODEL" \
    --views "$V" --threads "$THREADS" --repeats 5
  python -u scripts/distillation/benchmark_cpu.py --which teacher \
    --views "$V" --threads "$THREADS" --repeats 2
done
cat results/benchmarks/cpu_benchmark.jsonl
