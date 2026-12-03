#!/bin/bash
# Diagnose the non-monotonic student CPU latency vs batch size (see profile_student_cpu.py). Student only, 8 threads. From the repo root:
#   sbatch distill/run_profile_student.sh        # CKPT=runs/stage1_s320/last.pt ; output in logs/slurm_profile-student_<jobid>.out
# Expected ~5-10 min.

#SBATCH --job-name=profile-student
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH -t 00:30:00
#SBATCH --output=logs/slurm_%x_%j.out
#SBATCH --error=logs/slurm_%x_%j.err

PYTHON=/home/joycequ/efficientvit-depthanything/env/bin/python
CKPT=${CKPT:-runs/stage1_s320/last.pt}

module load miniforge
cd "$SLURM_SUBMIT_DIR"
hostname; lscpu | grep -E "Model name|^CPU\(s\)"
OMP_NUM_THREADS=8 PYTHONPATH=. $PYTHON -u -m distill.profile_student_cpu --ckpt "$CKPT" --threads 8
