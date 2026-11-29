#!/usr/bin/env bash
# Resolution study: train on low-detail photos (standard training and our technique), then test
# high-res- and low-res-trained models at several detail levels. Usage: bash hpc/submit_res.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
prev=""
for s in o_base_lowres b_segformer_std_lowres o_lowres b_segformer_lowres eval_res; do
  dep=${prev:+--dependency=afterany:$prev}
  # shellcheck disable=SC2086
  prev=$(sbatch --parsable --job-name="res-$s" --export=ALL,STAGE="$s" $dep hpc/final.slurm)
  echo "$s $prev"
done
