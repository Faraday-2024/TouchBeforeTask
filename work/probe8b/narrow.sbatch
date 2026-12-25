#!/bin/bash
#SBATCH -J m8b-narrow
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
test ! -e narrow/probes.npy
sha256sum docs/narrow.md src/narrow.py
srun python -B -u src/narrow.py
sha256sum narrow/{keys.npz,probes.npy} docs/narrow.md >narrow/inputs.sha256
date -u
