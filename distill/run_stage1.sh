#!/bin/bash
# One-shot stage-1 distillation on MIT ORCD Engaging. Fill in PYTHON / DATA_ROOT, then from the repo root:
#   sbatch distill/run_stage1.sh
# mit_normal_gpu allows at most 6 h per job. Training is resumable: if it times out, submit again
# and it continues from $OUT/last.pt.

#SBATCH --job-name=da3-distill
#SBATCH -p mit_normal_gpu
#SBATCH -G 1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 06:00:00
#SBATCH --output=logs/slurm_%x_%j.out
#SBATCH --error=logs/slurm_%x_%j.err

PYTHON=/home/joycequ/efficientvit-depthanything/env/bin/python       # <-- FILL IN (output of `which python` in your env)
DATA_ROOT=/home/joycequ/dataset/aria         # <-- FILL IN if different
OUT=runs/stage1

# ORCD provides Python via modules; load the same one you built your env with (adjust or delete if not needed).
module load miniforge

cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv
$PYTHON -m distill.train_stage1 \
    --data-root "$DATA_ROOT" --out "$OUT" \
    --student repvit_m1_5 \
    --buckets max 504x504 672x672 c700x504 c504x700 \
    --tokens-per-batch 20000 --frame-stride 10 --steps 20000 --workers 8
