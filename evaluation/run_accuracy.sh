#!/bin/bash
# Accuracy of one student (and DA3-GIANT) on the shared test set at 4 views, on one GPU.
# From the repo root, with TEST_ROOT (the folder with scenes 400..409) added to train/paths.env:
#   NAME=fastvit_sa24 CKPT=/path/to/runs/fastvit/best.pt sbatch evaluation/run_accuracy.sh
#   NAME=DA3-GIANT sbatch evaluation/run_accuracy.sh        # no CKPT: DA3-GIANT only
# Adds rows to results/accuracy_4views.csv; commit that file so the team shares one table.
# The 200 depth maps (<scene>.npz) and previews/ PNGs go to consistent_depthmaps/$NAME
# (set DEPTH_DIR to change). They contain ASE data, so that folder is git-ignored.

#SBATCH --job-name=eval_acc
#SBATCH -p mit_normal_gpu
#SBATCH --gpus=l40s:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 01:00:00
#SBATCH --output=logs/slurm_%x_%j.out
#SBATCH --error=logs/slurm_%x_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source train/paths.env
: "${TEST_ROOT:?add TEST_ROOT=<folder with the scene folders 400..409> to train/paths.env}"
: "${NAME:?set NAME=<model name for the CSV>, such as fastvit_sa24}"
[ -d "$TEST_ROOT/400/rgb" ] || { echo "ERROR: $TEST_ROOT has no 400/rgb" >&2; exit 2; }
${MODULES:-true}
[ -n "${HF_HOME:-}" ] && export HF_HOME
export HF_HUB_OFFLINE=1
mkdir -p logs

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
DEPTH_DIR="${DEPTH_DIR:-consistent_depthmaps/$NAME}"   # depth maps, git-ignored
PYTHONPATH=. "$PYTHON" -u -m evaluation.evaluate --data-root "$TEST_ROOT" --name "$NAME" \
    --teacher "${TEACHER:-depth-anything/DA3-GIANT}" --save-depth "$DEPTH_DIR" \
    ${CKPT:+--ckpt "$CKPT"} ${EXTRA_ARGS:-}
