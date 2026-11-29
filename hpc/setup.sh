#!/usr/bin/env bash
# One-time, on the LOGIN node (it has internet): venv, packages, and the pretrained weights,
# so the GPU jobs can run offline.
set -euo pipefail
cd "$(dirname "$0")/.."
source hpc/env.sh
[ -d "$VENV" ] || python -m venv --system-site-packages "$VENV"
source "$VENV/bin/activate"
pip install -r requirements.txt
python - <<'PY'
import timm
from transformers import SegformerForSemanticSegmentation
timm.create_model("convnext_tiny.fb_in22k_ft_in1k", pretrained=True, features_only=True)
SegformerForSemanticSegmentation.from_pretrained("nvidia/mit-b3", num_labels=4, ignore_mismatched_sizes=True)
print("pretrained weights cached")
PY
ls "$DATA_ROOT/external/MOBIUS.zip" || echo "Put MOBIUS.zip in $DATA_ROOT/external/ (see README)"
