#!/bin/bash
# Held-out TEST-scene accuracy of a stage-1 checkpoint (GPU). From the repo root:
#   sbatch distill/run_eval_stage1.sh                                              # baseline
#   sbatch --export=ALL,CKPT=runs/stage1_s320_xview/last.pt,VIEWS=4 distill/run_eval_stage1.sh   # cross-view, 4 views
# Writes <ckpt dir>/eval_test.json (eval_test_mv4.json for VIEWS=4).

#SBATCH --job-name=da3-eval
#SBATCH -p mit_normal_gpu
#SBATCH -G 1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH --output=logs/slurm_%x_%j.out
#SBATCH --error=logs/slurm_%x_%j.err

PYTHON=/home/joycequ/efficientvit-depthanything/env/bin/python
CKPT=${CKPT:-runs/stage1_s320/last.pt}
VIEWS=${VIEWS:-1}
SPLIT=${SPLIT:-distill/splits/ase_400_320-40-40_seed0.json}
MAX_ARG=${MAX_IMAGES:+--max-images $MAX_IMAGES}   # optional: evaluate an evenly spread subset (to compare with run_eval_cpu.sh)
FIRST_ARG=${FIRST_PER_SCENE:+--first-per-scene $FIRST_PER_SCENE --frame-stride ${STRIDE:-1}}   # e.g. FIRST_PER_SCENE=20 (STRIDE=1: consecutive frames)
OUT_ARG=${OUT:+--out $OUT}        # optional: OUT=path.json so a second eval set does not overwrite eval_test.json

module load miniforge
cd "$SLURM_SUBMIT_DIR"
$PYTHON -u -m distill.eval_stage1 --ckpt "$CKPT" --split-file "$SPLIT" --split test --views "$VIEWS" --workers 8 $OUT_ARG $MAX_ARG $FIRST_ARG
