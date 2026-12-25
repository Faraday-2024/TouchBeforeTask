#!/bin/bash
#SBATCH -J m8c-held
#SBATCH -p h100
# Set a node constraint here only when required by your cluster.

#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
# Activate a compatible Python environment before submitting this job.
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
hostname
date -u
test ! -e data/held.npy
sha256sum -c results/locked.sha256
sha256sum src/branches.py src/target.py
srun python -B -u src/branches.py
srun python -B -u src/target.py held
sha256sum data/held.npy results/branches.npz >results/held.sha256
date -u
