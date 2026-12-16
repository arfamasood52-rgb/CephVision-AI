# 🦷 CephVision

AI-powered **cephalometric analysis**: detects 19 landmarks on lateral X-rays, computes the **ANB angle**, and predicts the **skeletal class** (I / II / III).

## Models
- **Model 1:** ResNet-34 + U-Net (baseline)
- **Model 2:** ResNet-50 + U-Net
- **Model 3:** ResNet-34 + U-Net + ANB-angle loss

Each model is trained with 3 seeds on the Aariz dataset.

## Key finding
Landmark accuracy is similar across models (~1.84 mm). The ANB loss improves **ANB error (1.43° → 0.91°)** and **class accuracy (70.9% → 83.1%)**, with more stable results.

## Research focus
Landmark-to-diagnosis accuracy · multi-seed stability · cross-dataset testing (ISBI 2015, PKU) · referral of uncertain cases to an orthodontist

## Authors
<Arfa Masood
Laiba Rauf
Laiba Cheema,
Prof.Muhammad Hammad Ghulam Mustafa,
Superior University>
