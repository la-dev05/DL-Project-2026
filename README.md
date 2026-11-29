# Eye Surface Segmentation

Deep Learning course project, 2026.
Team: Lakshya Gupta, Aditya Tomar, Apurv Bhushan, Aashana Baldi.

**Task.** One RGB photo of an eye goes in. A map of the same size comes out that gives every pixel one of four classes: background, sclera, iris or pupil.

**Goal.** Match the best published model on normal photos, and stay robust on the photos where it breaks: very close-ups, strong glare, and frames with no eye at all.

The full report is in [`docs/report.md`](docs/report.md), and you can read it right here on GitHub. There is also an HTML copy, [`docs/report.html`](docs/report.html), with a zoomable diagram. Download it and open it in a browser.

## Results

All numbers are mIoU (mean intersection over union of the 4 classes, 1 = perfect) on the MOBIUS test split. The test split holds 381 photos of 35 people, none of whom appear in training. "Fake eyes" is the share of 536 face frames with no eye in which the model still paints an iris (lower is better).

| Model | Normal | Very close-up | Strong glare | Fake eyes | Weights | CPU time |
|---|---|---|---|---|---|---|
| U-Net (2015) | 0.818 | 0.189 | 0.248 | 95.1% | 7.2 M | 171 ms |
| RITnet (2019) | 0.808 | 0.162 | 0.258 | 91.8% | 0.25 M | 92 ms |
| SegFormer mit-b3 (2021), **baseline** | 0.817 | 0.270 | 0.416 | 91.8% | 47.2 M | 570 ms |
| **Ours** (final) | **0.821** | **0.742** | **0.668** | **0%** | 29.7 M | 178 ms |
| SegFormer trained our way (fairness check) | 0.824 | 0.747 | 0.689 | 0% | 47.2 M | 570 ms |

- **Very close-up:** the photo is cut so that the iris radius is 45% of the frame.
- **Strong glare:** level 5 of our glare test.
- **CPU time:** one 256 px photo on one CPU thread.

One change at a time (our architecture, see [`results/results.md`](results/results.md) and [`results/results_v2.md`](results/results_v2.md)):

| Training | Normal | Very close-up | Strong glare | Fake eyes |
|---|---|---|---|---|
| Standard (MOBIUS only, basic augmentation) | 0.816 | 0.155 | 0.411 | 97.8% |
| + camera effects | 0.827 | 0.140 | 0.724 | 87.7% |
| + close-ups, face photos, SBVPI (final) | 0.821 | 0.742 | 0.668 | 0% |

**Resolution study** ([`results/results_res.md`](results/results_res.md)). Test photos were shrunk to as little as 64 px of real detail, then scaled back to 512 px.
- With standard training, both models lose about 0.02 mIoU.
- Our model with our training loses only 0.005.
- Our best model, trained on 128 px detail, scores 0.826 on sharp photos and 0.822 at 64 px.

**Limitations.**
- On normal photos the gain is small (+0.004).
- Each model was trained once, with one seed.
- On the small fully labeled SBVPI test set (25 photos), SegFormer is slightly ahead: 0.919 vs. 0.907.

## Method

1. **Architecture** (`seg/models/baselines.py`, `EncUNet`):
   - A ConvNeXt-Tiny encoder, pretrained on ImageNet-22k, gives feature maps at 1/4, 1/8, 1/16 and 1/32 size.
   - A U-Net decoder grows the map back to full size in four steps. Each step joins the encoder map of the same size (skip connection).
   - The last step also joins a small 2-convolution stem on the full-size photo, so edges stay sharp.
   - The encoder learns 10 times slower than the new decoder.

   The architecture diagram is in [`docs/final_model.svg`](docs/final_model.svg).
2. **Loss** (`seg/losses.py`), the same for every model:
   - Cross-entropy, plus soft Dice per class, so the tiny pupil counts.
   - Plus 0.3 × the boundary loss of Kervadec et al., which multiplies each predicted probability by its signed distance to the true edge. Its weight ramps up over 5 epochs.
   - For photos where only the sclera is drawn, a partial term −log(1 − p_sclera) on the pixels known not to be sclera.
3. **Data** (`scripts/prepare_v2.py`, `seg/data/dataset.py`):
   - Iris-centered zoom crops on 6 in 10 eye photos (iris radius 8% to 48% of the frame).
   - 565 FFHQ face photos labeled all background, with an ignored ellipse around each eye.
   - 1,633 SBVPI photos (86 fully labeled, 1,547 sclera only).
4. **Camera effects** (`seg/camera.py`, `seg/camera_aug.py`):
   - On 7 in 10 training photos, a physically motivated phone-camera rendering at random strength. It can add defocus, hand-shake blur, low light with sensor noise, glare and reflections, haze or lens smudge, white-balance error, denoising smear and JPEG.
   - Only a small roll or tilt moves pixels, and the mask gets the same warp, so the label stays exact.
   - The same code renders the fixed-seed robustness test in `eval.py`.

All models share the same data split, loss, optimizer (AdamW, lr 6e-4, weight decay 0.01, 2 warm-up epochs, cosine decay), batch size 16 and input size 512.

## Repository layout

```
configs/            base.yaml (defaults), mobius.yaml (MOBIUS only), mobius_v2.yaml (+ SBVPI, FFHQ, close-ups), toy.yaml
seg/                library code
  camera.py         phone-camera effects renderer (numpy + OpenCV)
  camera_aug.py     camera effects as an augmentation, mask kept aligned
  data/             dataset discovery, mask decoding, dataset + augmentation
  models/           U-Net, RITnet, SegFormer wrapper, ours (EncUNet)
  losses.py         CE + Dice + boundary + partial
  metrics.py        IoU, Dice, boundary F1, iris/pupil center error
train.py            train one model
eval.py             test metrics, robustness sweep, speed, figures
scripts/            data preparation, extra evaluations, report builder, smoke test
hpc/                Slurm jobs for every run in the report
results/            result tables (.md/.json), robustness curves, per-epoch training logs
docs/               report (Markdown and HTML, no dataset photos), figures and the architecture diagram
```

## How to reproduce

### 1. Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Quick check on synthetic fake eyes (no real data needed, a few minutes on a CPU):

```bash
bash scripts/smoke_test.sh
```

### 2. Get the data

None of the datasets are included in this repository, and they must never be committed.

| Dataset | Use | How to get it |
|---|---|---|
| MOBIUS (Vitek et al. 2020) | main train/val/test | Request it from the University of Ljubljana (research use). Put the zip at `$DATA_ROOT/external/MOBIUS.zip`. |
| SBVPI (Vitek et al. 2020) | extra close-up photos | Same group, same terms. Put the zip at `$DATA_ROOT/external/SBVPI.zip`. |
| FFHQ (Karras et al. 2019) | "no eye" face photos | Run `scripts/get_ffhq.py` (CC BY-NC-SA 4.0). |

```bash
export DATA_ROOT=/path/to/data
python scripts/inspect_masks.py --config configs/mobius.yaml --samples 20   # check the mask colors
python scripts/prepare.py --config configs/mobius.yaml                      # MOBIUS-only index, person split
python scripts/get_ffhq.py select --out $DATA_ROOT/ffhq
python scripts/get_ffhq.py fetch  --out $DATA_ROOT/ffhq
python scripts/get_ffhq.py irises --out $DATA_ROOT/ffhq --model face_landmarker.task   # see the script for MediaPipe setup
python scripts/prepare_v2.py --config configs/mobius_v2.yaml                # + SBVPI + FFHQ, same person split
```

### 3. Train and evaluate

Every run in the report is one line in [`hpc/final.slurm`](hpc/final.slurm). For example:

```bash
# baseline: SegFormer, standard training
python train.py --config configs/mobius.yaml --name b_segformer --epochs 40 --set model.name=segformer aug.sim.enabled=false
# ours, final
python train.py --config configs/mobius_v2.yaml --name o_full --epochs 20 --set model.name=encunet aug.sim.enabled=true
# evaluation
python eval.py --config configs/mobius.yaml --runs b_segformer o_full --out runs/_final --device cuda
python scripts/eval_v2.py --config configs/mobius_v2.yaml --runs b_segformer o_full --out runs/_final_v2
```

On a Slurm cluster, run these:
- `bash hpc/setup.sh` once, on the login node.
- Then `bash hpc/submit_final.sh` for the 7 main runs and their evaluation.
- Then `bash hpc/submit_res.sh` for the resolution study.

The runs in the report used one 24 GB GPU slice. Each run took up to about 4 hours.

## Credits

- Data: MOBIUS and SBVPI, University of Ljubljana, Faculty of Computer and Information Science (Vitek et al., 2020). FFHQ (Karras et al., 2019) and FFHQ-Aging labels (Or-El et al., 2020).
- Models: U-Net (Ronneberger et al., 2015). RITnet (Chaudhary et al., 2019), re-implemented from the authors' public description and code. SegFormer (Xie et al., 2021) through Hugging Face `transformers`. ConvNeXt (Liu et al., 2022) through `timm`.
- Losses: Dice (Milletari et al., 2016), boundary loss (Kervadec et al., 2019).

## License

The code is under the MIT License (see [LICENSE](LICENSE)). The RITnet re-implementation follows RITnet's own MIT License, and its notice is kept in the same file. The datasets are not included and keep their own terms.
