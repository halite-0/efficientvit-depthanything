#!/bin/bash
#SBATCH --job-name=latency_cpu
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=results/slurm/%x-%j.out
#SBATCH --error=results/slurm/%x-%j.err
#
# CPU end-to-end latency, 8 threads, 700x700, first N = 1,2,4,8,16 frames of each held-out
# scene (400-409) processed together as one multi-view input. Student then DA3-GIANT.
#   sbatch scripts/distillation/latency_cpu.sbatch
#   WHO=student sbatch ...        # one model only
#   SCENES=3 sbatch ...           # fewer scenes if DA3-GIANT at N=16 is too slow
# Results: results/benchmarks/latency_cpu/{tinyvit,da3_giant}.csv, summary.md, latency_vs_views.png

source "$HOME/.bashrc"
module load miniforge
set -euo pipefail
REPO=/home/radiaw/Desktop/tinyml/efficientvit-depthanything
cd "$REPO"
conda activate da3
export PYTHONPATH="$REPO/scripts/distillation:$REPO:$REPO/Depth-Anything-3/src:${PYTHONPATH:-}"
export DA3_LOG_LEVEL=WARN
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export OMP_PROC_BIND=close OMP_PLACES=cores   # pin one thread per core

WHO="${WHO:-all}"
SCENES="${SCENES:-0}"
MODEL="${MODEL:-results/distill/tinyvit_da3giant/tinyvit_da3_standalone.pt}"
NAME="${NAME:-tinyvit}"
MAN="${MAN:-data/distillation/ase_holdout400/test.jsonl}"
mkdir -p results/slurm results/benchmarks/latency_cpu
lscpu | grep -E "Model name|^CPU\(s\)|Thread|Core|Socket" || true
echo "taskset: $(taskset -cp $$)"

if [[ "$WHO" == "all" || "$WHO" == "student" ]]; then
  python -u scripts/distillation/latency_bench.py --which student --model "$MODEL" --name "$NAME" \
    --manifest "$MAN" --threads 8 --res 700 --views 1 2 4 8 16 --scenes "$SCENES"
fi
if [[ "$WHO" == "all" || "$WHO" == "teacher" ]]; then
  python -u scripts/distillation/latency_bench.py --which teacher \
    --manifest "$MAN" --threads 8 --res 700 --views 1 2 4 8 16 --scenes "$SCENES"
fi
python -u scripts/distillation/latency_bench.py --summarize
