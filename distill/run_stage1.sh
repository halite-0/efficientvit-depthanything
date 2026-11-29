#!/bin/bash
# Slurm: stage-1 feature distillation (DA3-LARGE backbone -> RepViT) on ASE.
#
# Submit FROM THE REPO ROOT:
#   MODE=overfit sbatch distill/run_stage1.sh     # 1) quick real-teacher sanity test (~minutes)
#   sbatch distill/run_stage1.sh                  # 2) full run (MODE=full is the default)
# Logs land in the repo root as slurm_da3-distill_<jobid>.out/.err (no log dir needed).
# If the job hits the time limit, just submit the same command again: it resumes from <OUT>/last.pt.
#
# >>> EDIT THESE THREE THINGS FOR YOUR CLUSTER <<<
#   (a) the #SBATCH lines below (uncomment/fill --partition and --account if your cluster needs them)
#   (b) ENV_ACTIVATE: how to activate your Python env (default tries $VENV, then conda)
#   (c) optionally override settings at submit time, e.g.  STEPS=5000 STUDENT=repvit_m0_9 sbatch distill/run_stage1.sh

#SBATCH --job-name=da3-distill
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=slurm_%x_%j.out
#SBATCH --error=slurm_%x_%j.err
##SBATCH --partition=<gpu-partition>
##SBATCH --account=<account>

set -euo pipefail

MODE="${MODE:-full}"                                   # overfit | full
DATA_ROOT="${DATA_ROOT:-/home/joycequ/dataset/aria}"
STUDENT="${STUDENT:-repvit_m1_5}"
TOKENS_PER_BATCH="${TOKENS_PER_BATCH:-20000}"          # lower (e.g. 10000) if you run out of GPU memory
FRAME_STRIDE="${FRAME_STRIDE:-10}"
STEPS="${STEPS:-20000}"
BUCKETS="${BUCKETS:-max 504x504 672x672 c700x504 c504x700}"

# ---- environment: set ONE of VENV / CONDA_ROOT(+CONDA_ENV) / MODULES at submit time, or edit the defaults ----
VENV="${VENV:-}"                                       # e.g. VENV=$HOME/da3-prof  (dir containing bin/activate)
CONDA_ROOT="${CONDA_ROOT:-$HOME/miniconda3}"
CONDA_ENV="${CONDA_ENV:-da3-prof}"

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
if [ -n "${MODULES:-}" ]; then module load $MODULES; fi
if [ -n "$VENV" ]; then
  source "$VENV/bin/activate"
elif [ -f "$CONDA_ROOT/bin/activate" ]; then
  source "$CONDA_ROOT/bin/activate" "$CONDA_ENV"
else
  echo "!! no Python env found. Submit with VENV=/path/to/venv (or CONDA_ROOT=... CONDA_ENV=...)" >&2; exit 1
fi

echo "== node $(hostname)  $(date)  mode=$MODE"
python --version
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'; print('torch', torch.__version__, torch.cuda.get_device_name(0))"

# Compute nodes may be offline: weights must already be cached (see notes). Uncomment once cached:
# export HF_HUB_OFFLINE=1

if [ "$MODE" = "overfit" ]; then
  # 16 images, one fixed shape, real teacher. Feature loss should fall toward ~0; if not, DON'T start the full run.
  OUT="${OUT:-runs/overfit}"
  python -m distill.train_stage1 \
      --data-root "$DATA_ROOT" --out "$OUT" --student "$STUDENT" \
      --overfit 16 --steps 300 --buckets 504x504 --loss rel --workers 0 --ckpt-every 100 --depth-every 100
else
  OUT="${OUT:-runs/stage1_$STUDENT}"
  python -m distill.train_stage1 \
      --data-root "$DATA_ROOT" --out "$OUT" --student "$STUDENT" \
      --buckets $BUCKETS --tokens-per-batch "$TOKENS_PER_BATCH" --frame-stride "$FRAME_STRIDE" \
      --steps "$STEPS" --workers 8
fi
echo "== done $(date)"
