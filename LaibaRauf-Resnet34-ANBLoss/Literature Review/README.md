# Literature Review Matrix — CephVision AI

> Structured summary of **13 unique peer-reviewed papers (2020–2026)** on AI in dental and cephalometric X-ray analysis, compiled from **20 uploaded PDFs** (identical duplicate copies merged).  
> **Source file:** `13 paper review.xlsx`

## Contents
- **Sheet 1 — `Literature Review`:** Full comparison across 11 fields (`#`, Reference, Year, Proposed Approach, Methodology, Dataset, Type of Diagnosis, Data Preprocessing, Features, Results, Limitations).
- **Sheet 2 — `Uploaded Files Map`:** Mapping of all 20 PDF files to the 13 unique papers after deduplication.

## Scope & Breakdown
- **By Year:** `2020` (2) · `2021` (1) · `2023` (3) · `2024` (2) · `2025` (2) · `2026` (3)
- **By Task:**
  - **Cephalometric landmark detection:** 11 papers (4 also evaluate 8 clinical measurements / skeletal classification; 1 introduces the Aariz + CVM stage dataset)
  - **Mandibular growth prediction (ML regression):** 1 paper (*Zakhar et al., 2023*)
  - **Dental caries segmentation (panoramic X-rays):** 1 paper (*Alharbi et al., 2023*)

## Papers at a Glance
| # | Paper (Year) | Approach | Main Dataset(s) | Key Result |
|---|---|---|---|---|
| 1 | Lee et al. (2020) | Bayesian CNN (95% confidence regions) | ISBI 2015 | MRE 1.53 mm; SDR 82.11% (2 mm) |
| 2 | Song et al. (2020) | Registration + ResNet50 | ISBI 2015, Shandong | MRE 1.077 / 1.542 mm; SDR 86.4% / 74.0% (2 mm) |
| 3 | Kwon et al. (2021) | Multistage DeepLabv3 (probabilistic) | ISBI 2015 | MRE 1.12 / 1.41 mm; SDR 86.91% / 77.16% (2 mm) |
| 4 | Zakhar et al. (2023) | 7 ML models (Class II growth) | AAOF Legacy (123 males) | 2-yr MAE 2.11 mm (Lasso, ICC 0.91) |
| 5 | Neeraja & Anbarasi (2023) | CephXNet (CNN + SE attention) | ISBI 2015, UAE private | MRE 0.92 / 1.41 mm; SDR 88.06% / 78.72% (2 mm) |
| 6 | Alharbi et al. (2023) | U-Net / U-Net++ / U-Net3+ | Ivisionlab DNS panoramic | Acc 95%, IoU 0.67, Dice 0.60 (U-Net3+) |
| 7 | Jishnu S et al. (2024) | EfficientNetB7 ROI regression | ISBI 2015 + Kerala (600) | Detection 90.7–99.9%; RMSE ~8–16 px |
| 8 | Rashmi et al. (2024) | UNet/UNet++ + XGBoost ensemble | ISBI 2015, Mysuru private | ISBI: MRE 1.27 mm; SDR 83.61% (2 mm) |
| 9 | Sumon et al. (2025) | Self-CephaloNet (HRNetV2 + Self-ONN) | ISBI 2015, PKU ext. | Avg SDR 82.25% (2 mm); PKU MRE 2.79 mm |
| 10 | Khalid et al. (2025) | Aariz benchmark + 2-stage CNN | Aariz (1,000, 7 devices) | Baseline MRE 1.789 mm; SDR 78.44% (2 mm) |
| 11 | Akre et al. (2026) | YOLOv12 bounding-box detection | ISBI 2015 + Zeng (499) | 80.57% within 2 mm; mAP@0.5 = 0.566 |
| 12 | Szwarczyńska et al. (2026) | VGG-19/AFPF + 4-view ensemble | Lindner (ISBI-type), Poznan | 83-lmk MRE 2.12 mm; SDR 72.22% (2.5 mm) |
| 13 | Özcan & Allaf (2026) | Cross-domain benchmark (4 families) | ISBI 2015, Aariz | Cross-dataset error rose 155–426% |

## Key Gaps Identified (Link to CephVision AI)
- **Domain shift:** 9 studies rely on ISBI 2015 (plus 1 on the Lindner et al. ISBI-type set), while only 2 include the multi-device **Aariz** benchmark; error jumps sharply on unseen datasets/devices.
- **Rare uncertainty estimates:** Only 2 papers (*Lee et al., 2020*; *Kwon et al., 2021*) produce probabilistic confidence regions.
- **Clinical metrics gap:** Even the latest cross-domain benchmark (*Özcan & Allaf, 2026*) does not evaluate clinical angles (`SNA`, `SNB`, `ANB`).

## Key Abbreviations
`SDR` Successful Detection Rate · `MRE` Mean Radial Error · `ROI` Region of Interest · `SCR` Successful Classification Rate · `MAE` Mean Absolute Error
