#!/bin/bash
#SBATCH -J m8h-learn
#SBATCH -p h100
# Set a node constraint here only when required by your cluster.
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:22:00
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
# Activate a compatible Python environment before submitting this job.
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
hostname
date -u
test ! -e data/targets.npz
test ! -e results/codes.npz
test ! -e results/strict_0.pt
test ! -e results/full_0.pt
sha256sum -c docs/early.sha256
sha256sum -c docs/probe.sha256
srun python -B -u src/learn.py
sha256sum results/fit.csv results/codes.npz results/*.pt
date -u
