#!/bin/bash
# CPU latency of student vs teacher (backbone and full depth pipeline), fp32. Default batch 1; for scaling over batch sizes:
#   sbatch -t 05:00:00 --mem=64G --export=ALL,BATCHES=1:2:4:8:16,OUT=runs/stage1_s320/latency_batch.json distill/run_latency.sh
# (LAT_MODE=batch|views|both; SIZES=504x504:700x700; LAT_SCENE=400 times REAL frames: the first N frames of scene 400). Also writes <OUT stem>_scaling.csv. From the repo root:
#   sbatch distill/run_latency.sh        # CKPT=... to choose; writes <ckpt dir>/latency.json (or OUT=path.json to keep the old one)
# Reserves a fixed 8 cores so timings are comparable; numbers are for that CPU model (see node in the log).

#SBATCH --job-name=da3-latency
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:40:00
#SBATCH --output=logs/slurm_%x_%j.out
#SBATCH --error=logs/slurm_%x_%j.err

PYTHON=/home/joycequ/efficientvit-depthanything/env/bin/python
CKPT=${CKPT:-runs/stage1_s320/last.pt}

module load miniforge
cd "$SLURM_SUBMIT_DIR"
hostname; lscpu | grep -E "Model name|^CPU\(s\)"
OMP_NUM_THREADS=8 $PYTHON -u -m distill.eval_stage1 --ckpt "$CKPT" --latency --threads 8 ${OUT:+--out $OUT} ${BATCHES:+--lat-batch-sizes ${BATCHES//[,:]/ }} ${LAT_MODE:+--lat-mode $LAT_MODE} ${SIZES:+--lat-sizes ${SIZES//[,:]/ }} ${LAT_SCENE:+--lat-scene $LAT_SCENE --split-file distill/splits/ase_400-409_extra.json}
