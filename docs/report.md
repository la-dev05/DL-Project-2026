<p><small>Deep Learning Course Project</small></p>

# Eye Surface Segmentation

### Robust to close-ups, glare and frames with no eye in real-world phone photos

Lakshya Gupta · Aditya Tomar · Apurv Bhushan · Aashana Baldi

> Our model beats the best published model (SegFormer) on normal photos, and beats it by a lot on hard photos: close-ups, glare, and photos with no eye.

| **0.821** | **0.74** | **0.67** | **0%** |
|:--|:--|:--|:--|
| ours, normal photos (baseline 0.817) | ours, very close-up (baseline 0.27) | ours, strong glare (baseline 0.42) | fake eyes on face photos (baseline 92%) |

*This is the Markdown copy of [`report.html`](report.html). It has the same text, tables and figures.*

## Task

Give every pixel of an eye photo one label: **sclera** (white), **iris** (coloured ring), **pupil** (black centre) or **background**.

- **Data:** MOBIUS, eye photos taken with phones, hand-labelled.
- **Test set:** 381 photos of people the models never saw while training.

## Baseline

We reviewed published models for this task and trained the main ones on the same data.

| Model | Paper | What it is | Why we picked it |
|:--|:--|:--|:--|
| U-Net | Ronneberger 2015 | Classic encoder–decoder CNN | Standard starting point |
| RITnet | Chaudhary 2019 | Small DenseNet-style CNN | Won the OpenEDS eye-segmentation challenge |
| **SegFormer (mit-b3)** | Xie 2021 | Transformer encoder + MLP decoder | Best published result on MOBIUS → **our baseline** |

## Our Model

**ConvNeXt-Tiny encoder + U-Net decoder.** The encoder (pretrained on ImageNet) finds features. The decoder builds the mask back to full size, using skip connections so edges stay sharp. All layers are trained.

![Our final model: ConvNeXt encoder + U-Net decoder](final_model.svg)

*Open [`final_model.svg`](final_model.svg) on its own to zoom in.*

### Reading the diagram, step by step

Follow the photo from the input (top left), down the purple encoder, across the bottom, and up the green decoder to the output (top right). Sizes are height × width × channels.

1. **Input** (512 × 512 × 3)
   The eye photo is resized to a 512 × 512 square. Each colour channel is shifted and scaled the same way as the ImageNet photos the encoder learned from.
   *Why:* The pretrained encoder expects images that look like its training data, in size and in colour range.
2. **Image stem** (512 × 512 × 16)
   Two small 3×3 filters run over the full-size photo, before any shrinking.
   *Why:* Shrinking loses fine detail. This keeps a sharp copy of edges (eyelid, iris rim) for the last decoder step.
3. **Stage 1** (128 × 128 × 96)
   A 4×4 filter with stride 4 cuts the image into small patches, then 3 ConvNeXt blocks learn simple patterns: edges, colours, texture.
   *Why:* Working at 1/4 size makes the network fast enough while still seeing fine detail.
4. **Stage 2** (64 × 64 × 192)
   Halve the size, double the channels, 3 more ConvNeXt blocks.
   *Why:* Each filter now covers a bigger part of the eye, so it can learn shapes like curves and circles.
5. **Stage 3** (32 × 32 × 384)
   Halve again, 9 ConvNeXt blocks. This is where most of the encoder's work happens.
   *Why:* Learns parts of the eye: the round iris, the dark pupil, the white sclera between the eyelids.
6. **Stage 4 (bottleneck)** (16 × 16 × 256)
   Halve once more, 3 ConvNeXt blocks (768 channels), then a 1×1 filter cuts the channels to 256.
   *Why:* Each position now sees almost the whole photo, so the model knows the overall layout: is there an eye, and where is it. The 1×1 filter makes the decoder smaller.
7. **Decoder step 1** (32 × 32 × 160)
   Double the size, stack it with Stage 3's output (skip connection), then two 3×3 filters mix them.
   *Why:* The bottleneck knows *what* is where but is blurry. The skip brings back *where exactly* from Stage 3.
8. **Decoder step 2** (64 × 64 × 96)
   Double the size, stack with Stage 2, two 3×3 filters.
   *Why:* Adds finer shape detail at a higher resolution.
9. **Decoder step 3** (128 × 128 × 64)
   Double the size, stack with Stage 1, two 3×3 filters.
   *Why:* Adds edge and texture detail from the first stage.
10. **Decoder step 4** (512 × 512 × 32)
    Grow ×4 to full size, stack with the image stem, two 3×3 filters.
    *Why:* Returns to the full photo size so every pixel gets its own answer; the stem makes the borders sharp.
11. **Output** (512 × 512 × 4)
    A 1×1 filter gives 4 scores per pixel. Softmax turns them into chances (background, sclera, iris, pupil). The highest chance wins.
    *Why:* This is the final eye mask: one label for every pixel.
12. **Skip connections (orange)**
    Copies of encoder outputs sent straight across to the decoder.
    *Why:* Without them the mask would be blurry and blocky. This is the key idea of U-Net.
13. **ConvNeXt block (box, bottom left)**
    7×7 filter on each channel → normalise → widen 4× → GELU → narrow back, then add the block's input.
    *Why:* A modern CNN block. Adding the input back (residual) lets us stack many blocks and still train them.
14. **Training (box, bottom left)**
    All layers learn. Loss = cross-entropy (each pixel right?) + Dice (overlap right?) + boundary (edges in the right place?). The pretrained encoder learns 10× slower than the new decoder.
    *Why:* The encoder already knows useful features from ImageNet; a slower rate keeps them while it adapts to eyes.

## Training Data

| Source | What it is | Training photos | Why we use it |
|:--|:--|--:|:--|
| MOBIUS | Eye photos taken with 3 phones, every pixel labelled | 2,603 | Main data. Same type of photo as the test set. |
| SBVPI (full labels) | Very sharp, high-resolution eye photos, every pixel labelled | 86 | More variety in eyes and cameras. |
| SBVPI (sclera only) | Only the white of the eye is labelled | 1,547 | Extra sclera examples. The loss only checks the labelled part. |
| FFHQ faces | Face photos, no eye in the crop | 565 | Teaches the model to answer "no eye" instead of inventing one. |

<small>Total 4,801 training photos. Validation: 584. Test: 381 MOBIUS photos of people never seen in training.</small>

Sample pictures are left out of this copy because the datasets are for research use only. They are in the full report shared with course staff.

## Training

### The training loop

1. **Pick 16 photos** at random (one batch) and apply the steps above to each.
2. **Forward pass:** the model predicts a label for every pixel.
3. **Loss:** compare with the true label: cross-entropy + Dice + 0.3 × boundary loss.
4. **Backward pass:** work out how each weight should change to lower the loss.
5. **Update:** AdamW moves every weight a small step (encoder 10× smaller steps than the decoder).
6. Repeat for all photos = **one epoch** (about 300 batches). We trained **20 epochs**.
7. After each epoch, score the **validation** photos. Keep the best version (epoch 13). The test photos are used only once, at the end.

## Fair Comparison

- Same test photos, same loss (cross-entropy + Dice + boundary), same GPU, same evaluation code for every model.
- Our model was also trained on **close-up crops**, a second eye dataset (**SBVPI**), **face photos with no eye** (so it learns to say "no eye"), and photos with added blur, darkness and glare.
- **Fairness check:** we also trained SegFormer with this same data. That shows how much comes from the data and how much from the model.

## Results

In the charts, grey is SegFormer (baseline) and blue is ours.

### Baseline vs. ours

![Baseline vs ours](figures/baseline_vs_ours.svg)

| Test set | SegFormer (baseline) | Ours |
|:--|--:|--:|
| Normal photos | 0.82 | 0.82 |
| Close-up (iris 30%) | 0.68 | 0.80 |
| Very close (iris 45%) | 0.27 | 0.74 |
| 2nd dataset (SBVPI) | 0.92 | 0.91 |
| SBVPI very close | 0.27 | 0.83 |

<small>Score = mIoU (0 to 1, higher is better). Close-up = image zoomed so the iris fills 30% or 45% of the frame, like a phone held close.</small>

### Bad photo conditions (strongest level)

![Bad conditions, strongest level](figures/bad_conditions.svg)

| Condition | SegFormer (baseline) | Ours |
|:--|--:|--:|
| Blur | 0.76 | 0.79 |
| Shake | 0.71 | 0.74 |
| Dark | 0.71 | 0.75 |
| Glare | 0.42 | 0.67 |
| Haze | 0.75 | 0.79 |

<small>Same test photos with heavy blur, shake, darkness, glare or haze added. Higher is better.</small>

### Photos with no eye

![Fake eyes on face photos](figures/no_eye.svg)

| Model | Fake eyes ↓ |
|:--|--:|
| SegFormer (baseline) | 92% |
| Ours | 0% |

<small>536 face photos where the frame has no eye (hair, nose, cheek). Share of frames where the model wrongly paints an iris or pupil. Lower is better.</small>

### Training and testing at different resolutions

Phone photos can be small or blurry. We trained each model twice: on full-detail photos (512 px) and on low-detail photos (shrunk to 128 px and stretched back). Then we tested every model at 4 detail levels, from 512 px down to 64 px.

#### Trained on sharp photos (512 px), tested on blurrier ones

![Score vs test photo detail, trained at 512 px](figures/resolution_train512.svg)

<small>Dashed = standard training, solid = our technique. Score = test mIoU, higher is better.</small>

#### Trained on blurry photos (128 px), tested on sharp and blurrier ones

![Score vs test photo detail, trained at 128 px](figures/resolution_train128.svg)

<small>Same models, trained only on low-detail photos. Dashed = standard training, solid = our technique.</small>

| Model | Trained at | Test 512 px | Test 256 px | Test 128 px | Test 64 px |
|:--|:--|--:|--:|--:|--:|
| SegFormer, standard training | 512 px | 0.817 | 0.818 | 0.814 | 0.799 |
| SegFormer, standard training | 128 px | 0.814 | 0.819 | 0.819 | 0.811 |
| Ours, standard training | 512 px | 0.816 | 0.821 | 0.817 | 0.796 |
| Ours, standard training | 128 px | 0.815 | 0.817 | 0.816 | 0.801 |
| SegFormer + our technique | 512 px | 0.824 | 0.824 | 0.823 | 0.818 |
| SegFormer + our technique | 128 px | 0.821 | 0.824 | 0.824 | 0.820 |
| Ours + our technique | 512 px | 0.821 | 0.821 | 0.820 | 0.816 |
| **Ours + our technique** | **128 px** | **0.826** | **0.826** | **0.826** | **0.822** |

- **Train sharp, test blurry:** little loss down to 128 px. At 64 px, standard training drops about 0.02.
- **Our technique keeps the score up:** at most 0.005 lost, even at 64 px. The blur and camera effects in training already teach the model to handle low detail.
- **Train blurry, test sharp:** no loss on sharp photos. Training on low detail costs nothing.
- **Best at every level:** ours with our technique, trained on low detail (0.826 at 512 px, 0.822 at 64 px).

### All models

| Model | Normal ↑ | Sclera Dice ↑ | Iris Dice ↑ | Pupil Dice ↑ | Edges (BF) ↑ | Very close-up ↑ | Strong glare ↑ | Fake eyes ↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| U-Net (2015) | 0.818 | 0.917 | 0.886 | 0.792 | **0.461** | 0.189 | 0.248 | 95% |
| RITnet (2019) | 0.808 | 0.907 | 0.880 | 0.786 | 0.434 | 0.162 | 0.258 | 92% |
| SegFormer (2021) — baseline | 0.817 | 0.916 | 0.889 | 0.787 | 0.459 | 0.270 | 0.416 | 92% |
| *Ours* | 0.821 | 0.918 | 0.890 | 0.795 | 0.454 | 0.742 | 0.668 | **0%** |
| SegFormer trained our way | **0.824** | **0.918** | **0.891** | **0.803** | 0.459 | **0.747** | **0.689** | **0%** |

<small>Bold = best in the column. ↑ higher is better, ↓ lower is better.</small>

### What made the difference

| Model | Normal ↑ | Very close-up ↑ | Strong glare ↑ | Fake eyes ↓ | Size | CPU time / photo |
|:--|--:|--:|--:|--:|--:|--:|
| SegFormer, standard training | 0.817 | 0.270 | 0.416 | 92% | 47 M | 570 ms |
| SegFormer, trained our way | 0.824 | 0.747 | 0.689 | 0% | 47 M | 570 ms |
| *Ours* | 0.821 | 0.742 | 0.668 | 0% | 30 M | 178 ms |

- **Most of the gain comes from how we train** (close-ups, no-eye photos, bad-light examples). SegFormer trained our way also improves a lot.
- **Our model gets about the same scores with 1.6× fewer parameters and is 3.2× faster.**

## Metrics

| Term | Meaning |
|:--|:--|
| **mIoU** | Mean Intersection over Union. Overlap between predicted and true mask, averaged over the 4 classes. 1 = perfect. Main score. |
| **Dice** | Another overlap score (same as F1). Used by the SegFormer paper. |
| **BF** | Boundary F1: how many edge pixels are within 2 pixels of the true edge. |
| **Close-up** | Test photo zoomed in so the iris fills 30% or 45% of the frame. |
| **Fake eye** | On a photo with no eye, the model still marks an iris or pupil. |
| **M params** | Million learned numbers in the model (model size). |

## Limitations

- On normal photos the gap is small (+0.004). The big wins are on hard photos.
- On SBVPI full photos the baseline is slightly better (0.919 vs 0.907); this set has only 25 test photos.
- Each model was trained once (one random seed), so small differences (under ~0.005) may be noise.
- Published papers use different train/test splits, so we compare against models we retrained on our split, not against numbers copied from papers.

## Conclusion

Our ConvNeXt + U-Net model, trained with close-ups, no-eye photos and bad-light examples, **beats the published baseline SegFormer**: slightly on normal photos, and by a large margin on close-ups (3×), strong glare, and photos with no eye (0% vs 92% false alarms). It is also smaller and faster.

## Data Credits

<small>Sample images are shown for non-commercial academic use.
MOBIUS: Vitek et al., "Exploring bias in sclera segmentation models", 2020 / MOBIUS dataset, University of Ljubljana.
SBVPI: Vitek et al., "A comprehensive investigation into sclera biometrics", 2020, University of Ljubljana.
FFHQ: Karras et al., "A Style-Based Generator Architecture for GANs", CVPR 2019, NVIDIA, CC BY-NC-SA 4.0.</small>
