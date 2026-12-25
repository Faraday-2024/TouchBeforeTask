#!/bin/bash
#SBATCH -J im-audit
#SBATCH -p h100
# Set a node constraint here only when required by your cluster.
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:05:00
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
# Activate a compatible Python environment before submitting this job.
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
hostname
date -u
sha256sum src/threshold.py src/check_tables.py docs/extension.md
srun python -B -u src/threshold.py
srun python -B -u src/check_tables.py
date -u
