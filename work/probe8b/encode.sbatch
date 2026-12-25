#!/bin/bash
#SBATCH -J m8b-frozen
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
test ! -e results/vectors.npz
sha256sum -c results/probes.sha256
(cd ../08a_sensory && for file in results/{frozen,extra,repeat}.sha256; do grep -E "  checkpoints/|  results/" "$file" | sha256sum -c -; done)
sha256sum src/encode.py src/train.py ../08a_sensory/results/scales.npz
srun python -B -u src/encode.py
sha256sum results/vectors.npz >results/vectors.sha256
date -u
