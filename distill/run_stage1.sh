#!/bin/bash
# One-shot stage-1 distillation. Fill in the three paths below, then from the repo root:
#   sbatch distill/run_stage1.sh
# If it hits the time limit, submit it again; it resumes from $OUT/last.pt.

#SBATCH --job-name=da3-distill
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=slurm_%x_%j.out
#SBATCH --error=slurm_%x_%j.err
##SBATCH --partition=<gpu-partition>
##SBATCH --account=<account>

PYTHON=/path/to/your/env/bin/python          # <-- FILL IN
DATA_ROOT=/home/joycequ/dataset/aria         # <-- FILL IN if different
OUT=runs/stage1

cd "$SLURM_SUBMIT_DIR"
$PYTHON -m distill.train_stage1 \
    --data-root "$DATA_ROOT" --out "$OUT" \
    --student repvit_m1_5 \
    --buckets max 504x504 672x672 c700x504 c504x700 \
    --tokens-per-batch 20000 --frame-stride 10 --steps 20000 --workers 8
