#!/bin/bash
#SBATCH --job-name=da3_distill
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=results/slurm/%x-%j.out
#SBATCH --error=results/slurm/%x-%j.err
#
# Usage (from the repo root - SLURM resolves the log paths relative to the submit dir):
#   mkdir -p results/slurm
#   MODE=smoke sbatch scripts/distillation/gpu_distillation.sbatch   # ~10 min pipeline check
#   sbatch scripts/distillation/gpu_distillation.sbatch              # train (+ eval when done)
#   MODE=eval  sbatch scripts/distillation/gpu_distillation.sbatch   # eval only
#
# Training auto-resumes from $OUT/last.pt, so if the job hits the time limit just
# submit it again. Check the partition's max walltime with:  sinfo -p mit_normal_gpu -o "%l"

source "$HOME/.bashrc"
set -euo pipefail

REPO=/home/radiaw/Desktop/tinyml/efficientvit-depthanything
cd "$REPO"
conda activate da3

export PYTHONPATH="$REPO/scripts/distillation:$REPO:$REPO/Depth-Anything-3/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export DA3_LOG_LEVEL=WARN            # silence DA3's per-forward INFO prints
# If compute nodes have no internet, pre-download on the login node (see RUNNING.md) and:
# export HF_HUB_OFFLINE=1

MODE="${MODE:-train}"
MANIFESTS="${MANIFESTS:-data/distillation/ase_manifests}"
OUT="${OUT:-results/distill/tinyvit_da3giant}"
STEPS="${STEPS:-20000}"
VIEWS="${VIEWS:-4}"
BATCH="${BATCH:-2}"
RES="${RES:-504}"
# Ray-distance -> Z-depth map for ASE GT (build once: python scripts/distillation/ase_ray_to_z.py)
COS_MAP="${COS_MAP:-results/ase_rgb_cos_theta.npy}"
GT_ARGS=(--gt-depth)
if [[ -f "$COS_MAP" ]]; then GT_ARGS+=(--gt-cos-map "$COS_MAP"); else echo "WARN: $COS_MAP missing - GT stays ray distance"; fi

mkdir -p results/slurm "$OUT"
echo "Job ${SLURM_JOB_ID:-local} on $(hostname) | MODE=$MODE OUT=$OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

if [[ "$MODE" == "smoke" ]]; then
  python -u scripts/distillation/selftest_cpu.py --manifest "$MANIFESTS/val.jsonl"
  python -u scripts/distillation/distill.py --smoke \
    --train-manifest "$MANIFESTS/train.jsonl" --val-manifest "$MANIFESTS/val.jsonl" \
    --out "$OUT" --views "$VIEWS" --batch "$BATCH" --process-res "$RES"
  python -u scripts/distillation/evaluate.py \
    --checkpoint "${OUT}_smoke/last.pt" --manifest "$MANIFESTS/test.jsonl" \
    --views 1 "$VIEWS" --limit 3 --vis 3 "${GT_ARGS[@]}" \
    --export "${OUT}_smoke/tinyvit_da3_standalone.pt"
  echo "SMOKE OK - outputs in ${OUT}_smoke"
  exit 0
fi

if [[ "$MODE" == "train" ]]; then
  python -u scripts/distillation/distill.py \
    --train-manifest "$MANIFESTS/train.jsonl" --val-manifest "$MANIFESTS/val.jsonl" \
    --out "$OUT" --steps "$STEPS" --views "$VIEWS" --batch "$BATCH" --process-res "$RES" \
    --workers 6 ${INIT_FROM:+--init-from "$INIT_FROM"}
fi

# Evaluate once training has finished (last.pt at the final step).
DONE=$(python - "$OUT/last.pt" "$STEPS" <<'PY'
import sys, torch, os
p, steps = sys.argv[1], int(sys.argv[2])
print(int(os.path.exists(p) and torch.load(p, map_location="cpu", weights_only=False)["step"] >= steps))
PY
)
if [[ "$MODE" == "eval" || "$DONE" == "1" ]]; then
  CKPT="$OUT/best.pt"; [[ -f "$CKPT" ]] || CKPT="$OUT/last.pt"
  python -u scripts/distillation/evaluate.py \
    --checkpoint "$CKPT" --manifest "$MANIFESTS/test.jsonl" \
    --views 1 "$VIEWS" 8 "${GT_ARGS[@]}" --vis 8 \
    --out "$OUT/eval_test" --export "$OUT/tinyvit_da3_standalone.pt"
else
  echo "Training not finished yet (resubmit this script to continue)."
fi

echo "Finished at $(date)"
