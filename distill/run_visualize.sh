#!/bin/bash
# Qualitative grid (RGB / GT / teacher / student / error) for the best..worst test scenes. From the repo root:
#   sbatch distill/run_visualize.sh        # RUN=runs/stage1_s320 to choose; writes $RUN/eval_qualitative.png

#SBATCH --job-name=da3-viz
#SBATCH -p mit_normal_gpu
#SBATCH -G 1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 00:20:00
#SBATCH --output=logs/slurm_%x_%j.out
#SBATCH --error=logs/slurm_%x_%j.err

PYTHON=/home/joycequ/efficientvit-depthanything/env/bin/python
RUN=${RUN:-runs/stage1_s320}

module load miniforge
cd "$SLURM_SUBMIT_DIR"
PYTHONPATH=. $PYTHON -u -m distill.visualize_eval "$RUN" --qualitative
