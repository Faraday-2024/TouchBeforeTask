#!/bin/bash
#SBATCH -J m8c-freshhold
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
test ! -e reuse/decisions.npz
sha256sum -c reuse/controller.sha256
sha256sum src/commit2.py src/held2.py src/target.py
srun python -B -u src/commit2.py
sha256sum reuse/{decisions,gains}.npz >reuse/decisions.sha256
cat reuse/decisions.sha256
srun python -B -u src/held2.py
sha256sum reuse/held.npy reuse/branches.npz >reuse/held.sha256
date -u
