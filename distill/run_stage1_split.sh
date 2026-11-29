#!/bin/bash
# Stage-1 distillation on the 320-scene train split of ASE 0-399 (val scenes drive the held-out depth check).
# Prereqs: sbatch distill/download_ase.sh finished, then
#   python distill/make_split.py --root ~/orcd/scratch/ase_0-399 --n 400 --val 40 --test 40 --seed 0
# From the repo root:  sbatch distill/run_stage1_split.sh      (resumable from $OUT/last.pt)

#SBATCH --job-name=da3-distill-s320
#SBATCH -p mit_normal_gpu
#SBATCH -G 1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 06:00:00
#SBATCH --output=logs/slurm_%x_%j.out
#SBATCH --error=logs/slurm_%x_%j.err

PYTHON=/home/joycequ/efficientvit-depthanything/env/bin/python
DATA_ROOT=/home/joycequ/orcd/scratch/ase_0-399
SPLIT=distill/splits/ase_400_320-40-40_seed0.json
OUT=runs/stage1_s320          # new dir: does not touch runs/stage1 (the 100-scene run)

module load miniforge
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv
$PYTHON -m distill.train_stage1 \
    --data-root "$DATA_ROOT" --split-file "$SPLIT" --out "$OUT" \
    --student repvit_m1_5 \
    --buckets max 504x504 672x672 c700x504 c504x700 \
    --tokens-per-batch 20000 --frame-stride 10 --epochs 20 --workers 8
