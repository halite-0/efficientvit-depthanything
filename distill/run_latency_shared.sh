#!/bin/bash
# Shared-protocol CPU latency for the 4-model comparison: student only, 700x700, fp32, 8 threads, DEPTH-ONLY head (as the tinyvit and
# fastvit benchmarks), real frames of scene 400 (first N frames), N = 1,2,4,8,16, in batch mode AND views mode. Rows are written as
# they finish. From the repo root:
#   sbatch distill/run_latency_shared.sh                     # CKPT=runs/stage1_s320/last.pt  ->  $OUT (default <ckpt dir>/latency_shared_scene400.json
#                                                            #  + the matching _scaling.csv); CL=0 for the default memory format
# Expected ~10-20 min of compute.

#SBATCH --job-name=latency-shared
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:45:00
#SBATCH --output=logs/slurm_%x_%j.out
#SBATCH --error=logs/slurm_%x_%j.err

PYTHON=/home/joycequ/efficientvit-depthanything/env/bin/python
CKPT=${CKPT:-runs/stage1_s320/last.pt}
CL=${CL:-1}     # 1 = student in channels_last (default; fixes the erratic batch 2-6 timings), 0 = default memory format
OUT=${OUT:-$(dirname "$CKPT")/latency_shared_scene400$([ "$CL" = 1 ] && echo _cl).json}

module load miniforge
cd "$SLURM_SUBMIT_DIR"
hostname; lscpu | grep -E "Model name|^CPU\(s\)"
OMP_NUM_THREADS=8 $PYTHON -u -m distill.eval_stage1 --ckpt "$CKPT" --latency --threads 8 --out "$OUT" \
    --depth-only-head --no-teacher-timing $([ "$CL" = 1 ] && echo --channels-last) --lat-mode both --lat-batch-sizes 1 2 4 8 16 --lat-sizes 700x700 --lat-repeats 5 \
    --lat-scene 400 --split-file distill/splits/ase_400-409_extra.json
