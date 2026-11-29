#!/usr/bin/env bash
# Quick end-to-end check on synthetic fake eyes (no real data needed, a few minutes on a laptop CPU).
# The numbers are meaningless; this only shows that every step runs.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
C=configs/toy.yaml
$PY scripts/make_toy_data.py --out data/toy
$PY train.py --config $C --name toy_unet   --set model.name=unet   aug.sim.enabled=true
$PY train.py --config $C --name toy_ritnet --set model.name=ritnet aug.sim.enabled=false
$PY eval.py  --config $C --runs toy_unet toy_ritnet --out runs/_toy_eval
echo "smoke test OK: see runs/_toy_eval/results.md"
