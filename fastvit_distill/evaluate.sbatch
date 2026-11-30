#!/bin/bash
#SBATCH --job-name=fastvit_eval
#SBATCH --partition=mit_normal_gpu
#SBATCH --gpus=l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%j.log

# Evaluate the best FastViT-SA12 checkpoint, then make the figures.
#
#     cd ~/TinyML && mkdir -p logs
#     sbatch fastvit_distill/evaluate.sbatch
#
# This uses the validation split. Once all decisions have been made, add "test"
# to the end of the sbatch command for the final comparison.

set -eo pipefail

SPLIT="${1:-val}"
PROJ="$HOME/TinyML"
RUN="$PROJ/runs/sa12_10ep"
OUT="$PROJ/eval/sa12_10ep_$SPLIT"
PYTHON="$PROJ/da3-py311/bin/python"
export PYTHONPATH="$PROJ/Depth-Anything-3/src"
export HF_HOME="$PROJ/hf_cache"
export HF_HUB_OFFLINE=1
unset HF_HUB_CACHE
cd "$PROJ/fastvit_distill"

echo "job $SLURM_JOB_ID on $(hostname), started $(date), split: $SPLIT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

"$PYTHON" -u evaluate.py \
  --root "$PROJ/data/ase_raw" \
  --checkpoint "$RUN/best.pt" \
  --split "$SPLIT" \
  --out "$OUT"

"$PYTHON" -u make_figures.py \
  --eval "$OUT" \
  --train-log "$RUN/metrics.jsonl" \
  --speed "$PROJ/student_test/student_results.json"

echo "job ended $(date)"
