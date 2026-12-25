#!/bin/bash
#SBATCH -J m8b-retake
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
test ! -e narrow/choice.npz
sha256sum -c narrow/fixed.sha256
sha256sum src/narrow_{lookup,work,score}.py
srun python -B -u src/narrow_lookup.py
sha256sum narrow/choice.npz > narrow/choices.sha256
cat narrow/choices.sha256
srun python -B -u src/narrow_work.py
srun python -B -u src/narrow_score.py
sha256sum narrow/*.csv narrow/work.npy narrow/components.npz > narrow/tables.sha256
date -u
