# CephVision: Cephalometric Landmark Detection with an ANB-Angle Loss

CephVision automatically locates **19 anatomical landmarks** on lateral cephalometric X-rays and uses them to
compute the **ANB angle** and classify the patient's **skeletal class (I / II / III)**, a key measurement in
orthodontic diagnosis.

This repository contains **Model 3**: a ResNet-34 + U-Net landmark detector trained with a
**differentiable ANB-angle loss**, so the network is optimised not only for point accuracy but also for the
clinical angle derived from those points.

## How it works

1. **Input:** a lateral cephalogram, padded to a 512×512 square so that angles are preserved.
2. **Network:** ResNet-34 encoder (ImageNet-pretrained) + U-Net decoder that predicts one heatmap per landmark.
3. **Coordinates:** a 2D soft-argmax layer turns each heatmap into (x, y) coordinates in a differentiable way.
4. **Loss:** Wing loss (coordinates) + heatmap MSE + **ANB loss** (L1 difference between predicted and
   ground-truth ANB, in degrees, weighted by `W_ANB = 0.5`).
5. **Output:** 19 landmark positions, the ANB angle (SNA − SNB, from Sella, Nasion, A point, B point), and the
   skeletal class (Class III: ANB < 0°, Class I: 0°–4°, Class II: > 4°).

## Results (Aariz test set, 150 images, mean ± std over 3 seeds)

| Model | MRE (mm) | SDR @ 2 mm (%) | ANB MAE (°) | Skeletal class accuracy (%) |
|---|---|---|---|---|
| ResNet-34 U-Net (baseline) | 1.85 ± 0.19 | 67.0 ± 5.3 | 1.43 ± 0.26 | 70.9 ± 6.5 |
| ResNet-50 U-Net | 1.84 ± 0.56 | 67.1 ± 13.2 | 1.55 ± 0.48 | 65.6 ± 12.1 |
| **ResNet-34 U-Net + ANB loss (Model 3)** | 1.84 ± 0.05 | 67.3 ± 2.0 | **0.91 ± 0.04** | **83.1 ± 2.5** |

Landmark accuracy is similar across models. The ANB loss mainly improves the **ANB angle and skeletal-class
prediction** and makes results more **stable across random seeds**.

## Quick start (Kaggle)

1. Add the Aariz dataset to a new Kaggle notebook (GPU T4, Internet on).
2. Paste `model3_resnet34_unet_anbloss_seed1.py` into a cell and run it (or use *Save & Run All*).
3. Outputs are saved in `/kaggle/working`:
   - `best_resnet34_unet_anbloss_seed1.pth` (best checkpoint)
   - `val_predictions_...` and `test_predictions_...` (`.npz` and `.csv`)

Change `SEED` and the file names to reproduce the other seeds.

## Dataset

[Aariz](<link to dataset>): lateral cephalograms with 19 annotated landmarks (700 train / 150 validation /
150 test). Please follow the dataset's license and cite the original paper.

## Limitations

- Evaluated on a single dataset with a 150-image test set.
- The ANB loss improves the supervised angle; it does not improve landmark localisation itself.
- This is a **research prototype and not a medical device**. It must not be used for clinical decisions.

## Citation / Authors

<Laiba Rauf,Superior University,2026>
