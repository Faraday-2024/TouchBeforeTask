#!/bin/bash
#SBATCH -J m8c-commit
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
test ! -e results/locked.npz
sha256sum -c results/actors.sha256
sha256sum src/target.py src/commit.py src/calibrate.py
srun python -B -u src/calibrate.py
sha256sum results/calibration.npy > results/calibration.sha256
srun python -B -u src/target.py demos
srun python -B -u src/commit.py
sha256sum results/{locked,forecast,gains}.npz results/calibration.npy data/demo.npy >results/locked.sha256
cat results/locked.sha256
date -u
