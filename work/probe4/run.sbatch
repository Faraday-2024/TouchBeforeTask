#!/bin/bash
#SBATCH -J im-active
#SBATCH -p h100
# Set a node constraint here only when required by your cluster.
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:12:00
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
# Activate a compatible Python environment before submitting this job.
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
hostname
date -u
sha256sum src/*.py run.sbatch docs/plan.md
case "$1" in
  collect) srun python -B -u src/collect.py ;;
  main) srun python -B -u src/active.py ;;
  verify) srun python -B -u src/verify.py ;;
  *) echo "use sbatch run.sbatch {collect|main|verify}"; exit 1 ;;
esac
date -u
