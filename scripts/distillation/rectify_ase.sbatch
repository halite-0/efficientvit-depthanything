#!/bin/bash
#SBATCH --job-name=ase_rectify
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=results/slurm/%x-%j.out
#SBATCH --error=results/slurm/%x-%j.err
#
# One-time: ASE fisheye (sideways) -> upright pinhole + Z-depth.
#   sbatch scripts/distillation/rectify_ase.sbatch
# Re-submitting skips scenes whose ZIP already exists, so each SIZE gets its own folder
# (pinhole_upright_<SIZE>); never mix sizes in one folder. Default SIZE=700 (DA3 input).
# Needs a conda env with projectaria-tools (keep it separate from da3):
#   conda create -n aria python=3.11 -y && conda activate aria
#   pip install projectaria-tools pillow numpy

source "$HOME/.bashrc"
set -euo pipefail
REPO=/home/radiaw/Desktop/tinyml/efficientvit-depthanything
cd "$REPO"
conda activate "${ARIA_ENV:-aria}"

python -u scripts/distillation/rectify_ase.py \
  --manifests data/distillation/ase_manifests \
  --size "${SIZE:-700}" \
  --out-root "/orcd/scratch/orcd/013/radiaw/da3/datasets/ASE/pinhole_upright_${SIZE:-700}" \
  --out-manifests data/distillation/ase_manifests_pinhole \
  --workers "${SLURM_CPUS_PER_TASK:-16}" \
  --frame-step "${FRAME_STEP:-1}"

du -sh "/orcd/scratch/orcd/013/radiaw/da3/datasets/ASE/pinhole_upright_${SIZE:-700}"
cat data/distillation/ase_manifests_pinhole/rectification.json
