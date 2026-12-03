#!/bin/bash
# Student depth images (200: scenes 400-409 x first 20 frames) in the shared results layout. From the repo root:
#   sbatch distill/run_export_results.sh      # CKPT=runs/stage1_s320/last.pt TAG=repvit -> $OUT_DIR (default results_raw/repvit)/{vis,depth}
# Then copy both folders into results/repvit/ on the consolidation branch (~60 MB).

#SBATCH --job-name=export-results
#SBATCH -p mit_normal_gpu
#SBATCH -G 1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 00:20:00
#SBATCH --output=logs/slurm_%x_%j.out
#SBATCH --error=logs/slurm_%x_%j.err

PYTHON=/home/joycequ/efficientvit-depthanything/env/bin/python
CKPT=${CKPT:-runs/stage1_s320/last.pt}
TAG=${TAG:-repvit}
OUT_DIR=${OUT_DIR:-results_raw/$TAG}

module load miniforge
cd "$SLURM_SUBMIT_DIR"
PYTHONPATH=. $PYTHON -u -m distill.export_results --ckpt "$CKPT" --tag "$TAG" --out-dir "$OUT_DIR"
