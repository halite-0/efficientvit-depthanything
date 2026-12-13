#!/bin/bash
# Full CPU latency sweep: the original DA3-GIANT teacher, plus every student (encoders unchanged), each with the original
# depth head (fp32) and the optimized head variants, over views 1 2 4 8 16 (same as the earlier sweeps). One job = one CPU.
# Only the decoder (depth head) is optimized; no encoder is changed.
# Students use random weights (speed doesn't depend on them), so no checkpoints are needed.
# From the repo root, with TEST_ROOT in train/paths.env:
#   mkdir -p logs results && sbatch evaluation/run_full_profile.sh
# Optional: TRUNKS="repvit_m2_3 fastvit_sa24"  VIEWS="1 2 4"  CSV=results/latency_full_profile.csv
#           HEAD_VARIANTS="fp32 fp32_channels_last bf16 bf16_channels_last bf16_channels_last_compile"
#           EXTRA_ARGS="--no-teacher"   (skips DA3-GIANT's encoder, which is most of the run time)
# Output: results/latency_full_profile.csv, one row per model and view count (see evaluation/profile_full.py).
# Needs train/teacher.py with make_head_fast, plus evaluation/profile_heads.py and profile_full.py.

#SBATCH --job-name=latency_experiment_profiling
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
[ -d "$TEST_ROOT/400/rgb" ] || { echo "ERROR: $TEST_ROOT has no 400/rgb" >&2; exit 2; }
${MODULES:-true}
[ -n "${HF_HOME:-}" ] && export HF_HOME
THREADS=8
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
mkdir -p logs results

hostname; lscpu | grep -oE "Model name.*|amx_bf16|avx512_bf16" | sort -u || true

PYTHONPATH=. "$PYTHON" -u -m evaluation.profile_full --data-root "$TEST_ROOT" --threads "$THREADS" \
    --teacher "${TEACHER:-depth-anything/DA3-GIANT}" --views ${VIEWS:-1 2 4 8 16} --csv "${CSV:-results/latency_full_profile.csv}" \
    ${TRUNKS:+--trunks $TRUNKS} ${HEAD_VARIANTS:+--head-variants $HEAD_VARIANTS} ${EXTRA_ARGS:-}
