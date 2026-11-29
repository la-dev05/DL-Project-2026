#!/usr/bin/env bash
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
# Every training run in the report, and the evaluations: baselines vs our model, same split, same loss.
# STAGE = one run name below, eval or eval_res. Submit with: bash hpc/submit_final.sh and bash hpc/submit_res.sh
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source hpc/env.sh
export HF_HUB_OFFLINE=1   # SegFormer / ConvNeXt weights were cached by hpc/setup.sh on the login node
M=configs/mobius.yaml      # MOBIUS only ("standard training")
V=configs/mobius_v2.yaml   # MOBIUS + SBVPI + FFHQ faces + iris-centred close-up crops ("our technique", with camera effects on)
echo "== $STAGE on $(hostname) at $(date)"; nvidia-smi -L || true
run() {  # name config epochs overrides...
  local n=$1 c=$2 e=$3; shift 3
  python train.py --config "$c" --name "$n" --epochs "$e" --set train.max_hours=3.8 "$@"
}
case "$STAGE" in
  # --- baselines (published models), standard augmentation only
  b_segformer) run b_segformer $M 40 model.name=segformer aug.sim.enabled=false ;;
  b_unet)      run b_unet      $M 40 model.name=unet      aug.sim.enabled=false ;;
  b_ritnet)    run b_ritnet    $M 40 model.name=ritnet    aug.sim.enabled=false ;;
  # --- ours, one addition at a time
  o_base)      run o_base      $M 40 model.name=encunet   aug.sim.enabled=false ;;
  o_sim)       run o_sim       $M 40 model.name=encunet   aug.sim.enabled=true ;;
  o_full)      run o_full      $V 20 model.name=encunet   aug.sim.enabled=true ;;   # FINAL MODEL
  # --- fairness check: the best baseline trained with our full recipe
  b_segformer_recipe) run b_segformer_recipe $V 20 model.name=segformer aug.sim.enabled=true ;;
  # --- resolution study: train on low-detail photos (factor 4 = 128 px of real detail)
  o_base_lowres)      run o_base_lowres      $M 40 model.name=encunet   aug.sim.enabled=false data.lowres_factor=4 ;;
  b_segformer_std_lowres) run b_segformer_std_lowres $M 40 model.name=segformer aug.sim.enabled=false data.lowres_factor=4 ;;
  o_lowres)           run o_lowres           $V 20 model.name=encunet   aug.sim.enabled=true data.lowres_factor=4 ;;
  b_segformer_lowres) run b_segformer_lowres $V 20 model.name=segformer aug.sim.enabled=true data.lowres_factor=4 ;;
  eval_res)  # high-res-trained (o_full, b_segformer_recipe) vs low-res-trained, tested at 512/256/128/64 px detail
    python scripts/eval_res.py --config $M --out runs/_res --runs \
      b_segformer b_segformer_std_lowres o_base o_base_lowres b_segformer_recipe b_segformer_lowres o_full o_lowres
    echo "ALL DONE: runs/_res" ;;
  eval)
    R="b_unet b_ritnet b_segformer o_base o_sim o_full b_segformer_recipe"
    R=$(for r in $R; do [ -f runs/$r/best.pt ] && echo -n "$r "; done)
    python eval.py --config $M --runs $R --out runs/_final --device cuda
    python scripts/eval_v2.py --config $V --runs $R --out runs/_final_v2
    echo "ALL DONE: runs/_final, runs/_final_v2" ;;
  *) echo "unknown STAGE $STAGE"; exit 1 ;;
esac
