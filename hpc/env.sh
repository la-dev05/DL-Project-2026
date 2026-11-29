# Environment for the Slurm jobs (sourced by every job). Edit the module and paths for your cluster.
COURSE_MODULES=${COURSE_MODULES:-python}             # a Python module that ships PyTorch (CUDA build)
module purge >/dev/null 2>&1 || true
for m in $COURSE_MODULES; do
  module load "$m" || { echo "ERROR: module '$m' is not available on $(hostname)"; return 1 2>/dev/null || exit 1; }
done
export DATA_ROOT=${DATA_ROOT:-/scratch/$USER/eyeseg}   # holds external/MOBIUS.zip, external/SBVPI.zip, ffhq/
export HF_HOME=${HF_HOME:-/scratch/$USER/hf}           # pretrained SegFormer / ConvNeXt weights
export TORCH_HOME=${TORCH_HOME:-/scratch/$USER/torch}
export PIP_CACHE_DIR=${PIP_CACHE_DIR:-/scratch/$USER/pip-cache}
export VENV=${VENV:-$HOME/envs/eyeseg}
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
if [ -f "$VENV/bin/activate" ]; then source "$VENV/bin/activate"; fi
true
