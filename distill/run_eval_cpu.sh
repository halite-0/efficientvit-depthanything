#!/bin/bash
# Accuracy eval in the DEPLOYMENT setting (CPU, fp32) on an evenly spread subset of the test frames, to check that the
# GPU bf16 numbers from run_eval_stage1.sh carry over. The teacher alone is ~9 s/frame on 8 threads, so keep N small.
# From the repo root:
#   sbatch distill/run_eval_cpu.sh                                  # CKPT=runs/stage1_s320/last.pt, N=100 frames (~25 min)
#   sbatch --export=ALL,CKPT=...,MAX_IMAGES=200 distill/run_eval_cpu.sh
# Compare against the SAME subset on GPU:
#   sbatch --export=ALL,CKPT=runs/stage1_s320/last.pt,MAX_IMAGES=100,OUT=runs/stage1_s320/eval_test_gpu_bf16_n100.json distill/run_eval_stage1.sh
# Writes <ckpt dir>/eval_test_cpu_fp32_n<N>.json

#SBATCH --job-name=da3-eval-cpu
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 03:00:00
#SBATCH --output=logs/slurm_%x_%j.out
#SBATCH --error=logs/slurm_%x_%j.err

PYTHON=/home/joycequ/efficientvit-depthanything/env/bin/python
CKPT=${CKPT:-runs/stage1_s320/last.pt}
N=${MAX_IMAGES:-100}
SPLIT=${SPLIT:-distill/splits/ase_400_320-40-40_seed0.json}
OUT=${OUT:-$(dirname "$CKPT")/eval_test_cpu_fp32_n$N.json}

module load miniforge
cd "$SLURM_SUBMIT_DIR"
hostname; lscpu | grep -E "Model name|^CPU\(s\)"
OMP_NUM_THREADS=8 $PYTHON -u -m distill.eval_stage1 --ckpt "$CKPT" --split-file "$SPLIT" --split test \
    --device cpu --max-images "$N" --batch-size 2 --workers 2 --out "$OUT"
