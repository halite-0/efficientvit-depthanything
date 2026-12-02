#!/bin/bash
# Render 700x700 depth images (shared blue colormap): first 20 consecutive frames of scenes 400-409 = 200 files. From the repo root:
#   sbatch distill/run_render_depth.sh                                              # student depth, RepViT baseline
#   sbatch --export=ALL,CKPT=runs/<run>/last.pt,WHICH=teacher distill/run_render_depth.sh   # also: gt, error
# Output: $OUT_DIR (default <ckpt dir>/render_400-409)/scene<ID>_f<FRAME>_<model>_<which>.png + manifest_<which>.json
# (~0.3-0.5 MB per PNG, so ~60-100 MB per set of 200: mind the home quota)

#SBATCH --job-name=da3-render
#SBATCH -p mit_normal_gpu
#SBATCH -G 1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 00:20:00
#SBATCH --output=logs/slurm_%x_%j.out
#SBATCH --error=logs/slurm_%x_%j.err

PYTHON=/home/joycequ/efficientvit-depthanything/env/bin/python
CKPT=${CKPT:-runs/stage1_s320/last.pt}
WHICH=${WHICH:-student}
OUT_DIR=${OUT_DIR:-$(dirname "$CKPT")/render_400-409}

module load miniforge
cd "$SLURM_SUBMIT_DIR"
PYTHONPATH=. $PYTHON -u -m distill.render_depth --ckpt "$CKPT" --which "$WHICH" --out-dir "$OUT_DIR" --first-per-scene "${FIRST_PER_SCENE:-20}" ${MODEL_TAG:+--model-tag $MODEL_TAG}
