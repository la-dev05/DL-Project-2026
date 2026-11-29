#!/usr/bin/env bash
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# Data preparation on CPU. STAGE = inspect | prepare | prepare_v2.
#   sbatch --job-name=prep-inspect --export=ALL,STAGE=inspect hpc/prepare.slurm
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source hpc/env.sh
echo "== $STAGE on $(hostname) at $(date)"
case "$STAGE" in
  inspect)    python scripts/inspect_masks.py --config configs/mobius.yaml --samples 20 --save_examples runs/_inspect ;;
  prepare)    python scripts/prepare.py --config configs/mobius.yaml --workers "${SLURM_CPUS_PER_TASK:-8}" ;;
  prepare_v2) python scripts/prepare_v2.py --config configs/mobius_v2.yaml --workers "${SLURM_CPUS_PER_TASK:-8}" ;;
  *) echo "unknown STAGE $STAGE"; exit 1 ;;
esac
