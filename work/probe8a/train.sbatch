#!/bin/bash
#SBATCH -J m8a-train
#SBATCH -p h100
# Set a node constraint here only when required by your cluster.
#SBATCH --gres=gpu:h100:1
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
test -f data/experience.npz
test ! -e results/codes.npz
sha256sum docs/plan.md src/train.py data/experience.npz
srun python -B -u src/train.py
sha256sum checkpoints/*.pt results/codes.npz > results/frozen.sha256
date -u
