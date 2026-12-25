#!/bin/bash
#SBATCH -J im-attribute
#SBATCH -p h100
# Set a node constraint here only when required by your cluster.
#SBATCH --cpus-per-task=2
#SBATCH --mem=5G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
# Activate a compatible Python environment before submitting this job.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
date -u
hostname
sha256sum src/*.py run.sbatch docs/plan.md results/bank.csv
srun python -B -u src/curves.py
srun python -B -u src/example.py
date -u
