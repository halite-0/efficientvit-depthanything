#!/bin/bash
# CPU latency (8 threads, fp32, encoder + depth-only head) of one student and DA3-GIANT.
# From the repo root, with TEST_ROOT (the folder with scenes 400..409) added to train/paths.env:
#   MODE=sweep   NAME=fastvit_sa24 CKPT=/path/to/runs/fastvit/best.pt sbatch evaluation/run_latency.sh
#   MODE=testset NAME=fastvit_sa24 CKPT=/path/to/runs/fastvit/best.pt sbatch evaluation/run_latency.sh
# sweep:   scene 400, frames 0..N-1, N = 1/2/4/8/16  -> results/latency_vs_views.csv
# testset: all 50 four-view groups of scenes 400-409 -> results/latency_testset_4views.csv
# DA3-GIANT is timed in the same job (most of the run time). EXTRA_ARGS="--no-teacher" skips it,
# only if DA3 is already in the CSV for the same CPU model. Commit the CSV so the team shares it.

#SBATCH --job-name=eval_lat
#SBATCH -p mit_normal
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 06:00:00
#SBATCH --output=logs/slurm_%x_%j.out
#SBATCH --error=logs/slurm_%x_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source train/paths.env
: "${TEST_ROOT:?add TEST_ROOT=<folder with the scene folders 400..409> to train/paths.env}"
: "${MODE:?set MODE=sweep or MODE=testset}"
[ -d "$TEST_ROOT/400/rgb" ] || { echo "ERROR: $TEST_ROOT has no 400/rgb" >&2; exit 2; }
${MODULES:-true}
[ -n "${HF_HOME:-}" ] && export HF_HOME
# the team compares CPU latency with 8 threads; keep -c 8 the same.
THREADS=8
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
mkdir -p logs

hostname; lscpu | grep -E "Model name|^CPU\(s\)" || true
PYTHONPATH=. "$PYTHON" -u -m evaluation.latency --mode "$MODE" --data-root "$TEST_ROOT" \
    --threads "$THREADS" --teacher "${TEACHER:-depth-anything/DA3-GIANT}" \
    ${NAME:+--name "$NAME"} ${CKPT:+--ckpt "$CKPT"} ${EXTRA_ARGS:-}
