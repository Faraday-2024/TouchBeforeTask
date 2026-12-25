#!/bin/bash
#SBATCH -J m8c-reuse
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
test ! -e reuse/actors.npz
sha256sum -c reuse/inputs.sha256
sha256sum src/relabel.py src/encode2.py
srun python -B -u src/relabel.py
sha256sum reuse/{actors.npz,calibration.npy} >reuse/controller.sha256
srun python -B -u src/encode2.py
sha256sum reuse/{initial,continuation}.npz >reuse/frozen.sha256
date -u
