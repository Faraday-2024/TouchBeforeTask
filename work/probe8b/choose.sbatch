#!/bin/bash
#SBATCH -J m8b-choose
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
test ! -e results/choice.npz
sha256sum -c results/vectors.sha256
sha256sum src/choices.py src/evaluate.py
srun python -B -u src/choices.py
sha256sum results/choice.npz results/near.npz > results/choices.sha256
cat results/choices.sha256
date -u
