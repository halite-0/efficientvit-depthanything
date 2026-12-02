#!/bin/bash
# Rows = test scenes (one frame each), columns = RGB | GT | DA3 teacher | student | cross-view student. From the repo root:
#   sbatch distill/run_visualize_grid.sh      # writes runs/stage1_s320/viz/test_grid_p1..p5.png (8 rows per page)
# Extra frames per scene: sbatch --export=ALL,PER_SCENE=3 distill/run_visualize_grid.sh

#SBATCH --job-name=da3-viz-grid
#SBATCH -p mit_normal_gpu
#SBATCH -G 1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 00:30:00
#SBATCH --output=logs/slurm_%x_%j.out
#SBATCH --error=logs/slurm_%x_%j.err

PYTHON=/home/joycequ/efficientvit-depthanything/env/bin/python
module load miniforge
cd "$SLURM_SUBMIT_DIR"
PYTHONPATH=. $PYTHON -u -m distill.visualize_grid --run runs/stage1_s320 --xview-run runs/stage1_s320_xview \
    --per-scene ${PER_SCENE:-1} --rows-per-page 8
