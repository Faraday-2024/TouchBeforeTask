#!/bin/bash
#SBATCH -J m8f-ctrl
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
test ! -e results/ctrl_codes.npz
test ! -e results/ctrl0.pt
sha256sum -c docs/inputs.sha256
srun python -B -u src/rank_control.py
sha256sum results/ctrl_codes.npz results/ctrl_train.csv
date -u
