## 📈 Comparison Results (Aariz test set, 150 images, 3 seeds per model)

| Model | MRE (mm) | SDR @ 2 mm | ANB MAE (°) | Class accuracy | Macro-F1 |
|---|---|---|---|---|---|
| M1: ResNet-34 U-Net | 1.85 ± 0.19 | 67.0% | 1.43 ± 0.26 | 70.9% ± 6.5 | 0.66 |
| M2: ResNet-50 U-Net | 1.84 ± 0.56 | 67.1% | 1.55 ± 0.48 | 65.6% ± 12.1 | 0.57 |
| **M3: ResNet-34 + ANB loss** | 1.84 ± 0.05 | 67.3% | **0.91 ± 0.04** | **83.1% ± 2.5** | **0.81** |

**Key findings**
- **Landmark accuracy is the same** for all models (~1.84 mm, no significant difference).
- **The ANB loss improves diagnosis:** ANB error drops by ~37% and skeletal-class accuracy rises by ~12 points
  (both significant vs. M1 and M2, Holm-corrected Wilcoxon).
- **More stable:** M3 varies far less between random seeds than M1 and M2.
- **Better agreement:** ANB correlation with ground truth r = 0.93 (vs 0.83 / 0.80); 95% limits of agreement
  narrow to [−2.3°, +2.5°] (vs about [−3.2°, +4.0°] and [−3.2°, +4.4°]).
- **Fewer class errors:** 76 misclassifications vs 131 (M1) and 155 (M2); most remaining errors are cases whose
  true ANB lies within 1° of a class boundary (0° or 4°).
- **Trade-off:** M3 is better on Lower incisor tip, Pogonion, Menton and Nasion, but worse on
  Gonion, Upper lip and Soft-tissue pogonion.

Figures and tables: `comparison_results/` (fig1–fig8, `FYP_comparison_tables.xlsx`).
