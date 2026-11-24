#!/bin/bash
# Slurm batch script: profile DA3 on ScanNet++ across several view counts.
#
# Submit from the repo root:
#   DATA_ROOT=/path/to/scannetpp sbatch profiling/run_profile.sh
#
# EDIT the #SBATCH lines below (partition/account/GPU names are cluster-specific).

#SBATCH --job-name=da3-profile
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=profiling/logs/%x_%j.out
#SBATCH --error=profiling/logs/%x_%j.err
##SBATCH --partition=<gpu-partition>
##SBATCH --account=<account>

set -euo pipefail

# ---- settings (override via environment variables when submitting) ----
DATA_ROOT="${DATA_ROOT:-/home/joycequ/dataset/scannetpp}"
DATASET="${DATASET:-scannetpp-da3}"       # or: scannetpp | generic
MODEL="${MODEL:-depth-anything/DA3-LARGE}" # HF id or local checkpoint dir
VIEWS="${VIEWS:-1 4 16 50 100}"
NUM_BATCHES="${NUM_BATCHES:-20}"
CONDA_ENV="${CONDA_ENV:-da3-prof}"
CONDA_ROOT="${CONDA_ROOT:-$HOME/miniconda3}"

# Slurm copies the script, so use the submit directory as the repo root.
REPO="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$REPO/profiling"
mkdir -p logs results

# ---- environment (edit if you use `module load` + venv instead of conda) ----
# Pick ONE by setting a variable at submit time (or edit the default below):
#   VENV=/path/to/venv                  -> sources $VENV/bin/activate
#   CONDA_ROOT=/path/to/conda  (+ CONDA_ENV=name)
#   MODULES="python/3.10 cuda"          -> `module load` these first (run before activation)
if [ -n "${MODULES:-}" ]; then module load $MODULES; fi
if [ -n "${VENV:-}" ]; then
  source "$VENV/bin/activate"
elif [ -f "$CONDA_ROOT/bin/activate" ]; then
  source "$CONDA_ROOT/bin/activate" "$CONDA_ENV"
else
  echo "!! no environment found: set VENV=... or CONDA_ROOT=... (see comments)" >&2; exit 1
fi

echo "== node: $(hostname)  date: $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python --version
python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'; print('torch', torch.__version__, torch.cuda.get_device_name(0))"

# ---- sweep over view counts; a failure (e.g. OOM) at one count doesn't stop the rest ----
for v in $VIEWS; do
  echo "=================== views=$v ==================="
  OP_FLAG=""
  [ "$v" = "4" ] && OP_FLAG="--op-profile"    # op table once, to avoid overwriting op_profile.txt
  python profile_da3.py \
      --data-root "$DATA_ROOT" --dataset "$DATASET" \
      --model "$MODEL" \
      --views "$v" --num-batches "$NUM_BATCHES" --warmup 3 \
      --out results $OP_FLAG \
    || echo "!! views=$v failed (likely OOM); continuing"
done

echo "== done: $(date)"
ls -la results
