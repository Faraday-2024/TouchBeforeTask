#!/bin/bash
#SBATCH -J im-probe
#SBATCH -p h100
# Set a node constraint here only when required by your cluster.
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
# Activate a compatible Python environment before submitting this job.
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
hostname
date -u
which python
python -V
sha256sum src/*.py run.sbatch
if [ -f docs/plan.md ]; then sha256sum docs/plan.md; fi
case "$1" in
  pilot) srun python -B -u src/probe.py checks/pilot --n 4 ;;
  main) srun python -B -u src/probe.py results --n 20
        srun python -B -u src/study.py results ;;
  check) srun python -B -u src/verify.py ;;
  *) echo "use sbatch run.sbatch {pilot|main|check}"; exit 1 ;;
esac
date -u
