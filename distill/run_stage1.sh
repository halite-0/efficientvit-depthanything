#!/bin/bash
# Slurm: stage-1 feature distillation (DA3-LARGE backbone -> RepViT) on ASE.
# Submit FROM THE REPO ROOT after `mkdir -p distill/logs`:
#   VENV=/path/to/venv sbatch distill/run_stage1.sh
# (or CONDA_ROOT=... CONDA_ENV=..., or MODULES="..." ; see profiling/run_profile.sh). Edit the #SBATCH lines for your cluster.

#SBATCH --job-name=da3-distill
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=distill/logs/%x_%j.out
#SBATCH --error=distill/logs/%x_%j.err
##SBATCH --partition=<gpu-partition>
##SBATCH --account=<account>

set -euo pipefail
DATA_ROOT="${DATA_ROOT:-/home/joycequ/dataset/aria}"
OUT="${OUT:-runs/stage1_repvit_m1_5}"
STEPS="${STEPS:-20000}"
STUDENT="${STUDENT:-repvit_m1_5}"
TOKENS_PER_BATCH="${TOKENS_PER_BATCH:-20000}"
FRAME_STRIDE="${FRAME_STRIDE:-10}"
BUCKETS="${BUCKETS:-max 504x504 672x672 c700x504 c504x700}"
CONDA_ENV="${CONDA_ENV:-da3-prof}"; CONDA_ROOT="${CONDA_ROOT:-$HOME/miniconda3}"

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p distill/logs "$OUT"

if [ -n "${MODULES:-}" ]; then module load $MODULES; fi
if [ -n "${VENV:-}" ]; then source "$VENV/bin/activate"
elif [ -f "$CONDA_ROOT/bin/activate" ]; then source "$CONDA_ROOT/bin/activate" "$CONDA_ENV"
else echo "!! set VENV=... or CONDA_ROOT=..." >&2; exit 1; fi

# Compute nodes may be offline: weights (DA3-LARGE, timm RepViT) must already be cached via a login-node run.
# export HF_HUB_OFFLINE=1   # uncomment once cached

nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch; assert torch.cuda.is_available(); print('torch', torch.__version__, torch.cuda.get_device_name(0))"

# Resumable: if the job hits the time limit, just resubmit the same command; it continues from $OUT/last.pt.
python -m distill.train_stage1 \
    --data-root "$DATA_ROOT" --out "$OUT" \
    --student "$STUDENT" --buckets $BUCKETS \
    --tokens-per-batch "$TOKENS_PER_BATCH" --frame-stride "$FRAME_STRIDE" \
    --steps "$STEPS" --workers 8
