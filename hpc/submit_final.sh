#!/usr/bin/env bash
# Submit the final comparison: 7 training runs one after another (1 GPU per user), then the evaluation.
# The most important runs go first. Each job waits for the previous one (afterany: a failed run does not
# block the rest). Usage: bash hpc/submit_final.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
prev=""
for s in b_segformer o_full b_segformer_recipe o_base o_sim b_unet b_ritnet eval; do
  dep=${prev:+--dependency=afterany:$prev}
  # shellcheck disable=SC2086
  prev=$(sbatch --parsable --job-name="final-$s" --export=ALL,STAGE="$s" $dep hpc/final.slurm)
  echo "$s $prev"
done
