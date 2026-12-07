#!/bin/bash
# Distill one student. From the repo root, after copying train/paths.example.env to train/paths.env and filling it in:
#   STUDENT=repvit sbatch train/run_train.sh                 # extra train.py flags: EXTRA_ARGS="--epochs 1"
#   STUDENT=repvit RUN_NAME=smoke EXTRA_ARGS="--cam-weight 0 --max-steps 200 --val-windows 8" sbatch -t 00:30:00 train/run_train.sh   # quick GPU check: sec_per_step, memory
#   STUDENT=tinyvit STUDENT_KWARGS='{"trunk": "tiny_vit_21m_512"}' sbatch train/run_train.sh
# Resumable: if the job hits the time limit (or the budget below), submit the same command again and it continues from last.pt.
# The #SBATCH lines below are examples for a 1-GPU, 6-hour partition: edit them for your cluster (or override on the sbatch command line,
# e.g. sbatch -p <partition> -t 12:00:00 ...). GIANT at 700 px x 4 views needs a GPU with >= 40 GB.

#SBATCH --job-name=distill
#SBATCH -p mit_normal_gpu
#SBATCH -G 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 06:00:00
#SBATCH --output=logs/slurm_%x_%j.out
#SBATCH --error=logs/slurm_%x_%j.err

set -u
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
[ -f train/paths.env ] || { echo "ERROR: train/paths.env not found. Run: cp train/paths.example.env train/paths.env, fill it in (see train/README.md), resubmit." >&2; exit 2; }
source train/paths.env
: "${STUDENT:?set STUDENT=<name registered in train/students/__init__.py>}"
TEACHER=${TEACHER:-depth-anything/DA3-GIANT}
for v in PYTHON DATA_ROOT OUT_ROOT; do [ -n "${!v:-}" ] || { echo "ERROR: $v is empty in train/paths.env" >&2; exit 2; }; done
[ -x "$PYTHON" ] || { echo "ERROR: PYTHON=$PYTHON is not an executable" >&2; exit 2; }
[ -d "$DATA_ROOT/0/rgb" ] || { echo "ERROR: DATA_ROOT=$DATA_ROOT has no 0/rgb (expected the scene folders 0..399)" >&2; exit 2; }
HF_HOME=${HF_HOME:-}
if [ -d "$TEACHER" ]; then      # TEACHER may be a plain folder with config.json + model.safetensors (no Hugging Face cache needed)
    [ -f "$TEACHER/config.json" ] && ls "$TEACHER"/*.safetensors >/dev/null 2>&1 || { echo "ERROR: TEACHER=$TEACHER needs config.json and a .safetensors file" >&2; exit 2; }
else
    [ -n "$HF_HOME" ] && [ -d "$HF_HOME/hub/models--${TEACHER//\//--}" ] || { echo "ERROR: teacher $TEACHER is not in the Hugging Face cache (HF_HOME='$HF_HOME'). Either set TEACHER=/path/to/folder (config.json + model.safetensors) in train/paths.env, or download it once on a node with internet (~5 GB for GIANT):" >&2
        echo "  HF_HOME=<cache dir> $PYTHON -c \"from huggingface_hub import snapshot_download as d; d('$TEACHER')\"" >&2; exit 2; }
fi
RUN_NAME=${RUN_NAME:-$STUDENT}              # output folder name: use another name for smoke tests, or they would be resumed by the real run
mkdir -p logs "$OUT_ROOT/$RUN_NAME"
${MODULES:-true}
[ -n "$HF_HOME" ] && export HF_HOME
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
SK=${STUDENT_KWARGS:-}; [ -z "$SK" ] && SK='{}'
TIME_BUDGET_MIN=${TIME_BUDGET_MIN:-330}     # leave ~30 min of the 6 h limit for the final checkpoint; set to match your -t

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
PYTHONPATH=. "$PYTHON" -u -m train.train --student "$STUDENT" --student-kwargs "$SK" --teacher "$TEACHER" \
    --data-root "$DATA_ROOT" --out "$OUT_ROOT/$RUN_NAME" --time-budget-min "$TIME_BUDGET_MIN" ${EXTRA_ARGS:-}
rc=$?
[ $rc -eq 3 ] && echo "stopped at the time budget: resubmit the same command to continue"
exit $rc
