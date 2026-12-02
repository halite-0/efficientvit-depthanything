#!/bin/bash
#SBATCH --job-name=fastvit_400_rawmaps
#SBATCH --partition=mit_normal_gpu
#SBATCH --gpus=l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.log

# Save the final FastViT-SA12's depth map for the 200 test images (the first 20
# frames of ASE scenes 400-409), formatted like the RepViT branch's images:
# raw fisheye crops, scaled to the ground truth, one PNG each.
#
#     cd ~/TinyML && mkdir -p logs
#     sbatch fastvit_distill/depth_maps_400_409_raw.sbatch

set -eo pipefail

PROJ="$HOME/TinyML"
export PYTHONPATH="$PROJ/Depth-Anything-3/src"
export HF_HOME="$PROJ/hf_cache"
export HF_HUB_OFFLINE=1
unset HF_HUB_CACHE
cd "$PROJ/fastvit_distill"

echo "job $SLURM_JOB_ID on $(hostname), started $(date)"

"$PROJ/da3-py311/bin/python" -u save_depth_maps.py \
  --root "$PROJ/data/ase_400_409" --scenes 400-409 --frames first --max-frames 20 \
  --raw-fisheye --model-tag fastvit_sa12 \
  --checkpoint "$PROJ/runs/sa12_10ep/best.pt" \
  --out "$PROJ/eval/400-409_raw/depth_maps"

echo "job ended $(date)"
