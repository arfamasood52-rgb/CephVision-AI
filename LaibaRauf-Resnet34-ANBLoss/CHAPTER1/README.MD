# Chapter 1: Introduction — CephVision AI

> **AI assists, doctor analyses.**  
> An AI-assisted system for automated cephalometric landmark detection, ANB-based skeletal classification, and uncertainty-aware referral.  
> **FYP ID:** `BSSE-FYP-F26-075` | **Program:** BS Software Engineering (FYP-I) | **The Superior University, Lahore**

## Overview
Before orthodontic treatment, orthodontists mark anatomical landmarks on a lateral cephalogram (side-view head X-ray) to measure jaw alignment. **CephVision AI** automatically detects **19 key landmarks**, computes the **ANB angle** (`SNA − SNB`) from **Sella (S)**, **Nasion (N)**, **Point A**, and **Point B**, and assigns the skeletal class:
- **Class III:** `ANB < 0°` (lower jaw relatively forward)
- **Class I:** `0° ≤ ANB ≤ 4°` (balanced jaws)
- **Class II:** `ANB > 4°` (upper jaw relatively forward)

Cases within **±1°** of the `0°` or `4°` cut-offs are borderline—a small landmark error (~1°) can flip the class. Instead of guessing silently, CephVision AI estimates confidence and flags uncertain cases for orthodontist review.

## Motivation
Manual tracing is time-consuming and subjective (reported inter-/intra-observer variation: ~0.5–1.5 mm). Current automated tools still leave four practical gaps:
1. Low average landmark error does not always translate to an accurate diagnosis.
2. Landmark-to-diagnosis transition is rarely evaluated.
3. Accuracy drops sharply on unseen devices/datasets (domain shift).
4. Existing tools rarely use uncertainty to decide when to refer a case to a clinician.

## Objectives
- **OBJ-01 (Point & Diagnosis):** Evaluate ANB error and skeletal class accuracy alongside landmark error.
- **OBJ-02 (Training Consistency):** Measure stability of both landmark and clinical outputs across repeated runs.
- **OBJ-03 (External Generalisation):** Assess performance on unseen external benchmarks (**ISBI 2015** and **PKU**).
- **OBJ-04 (Refer to Human):** Design and test an uncertainty-based rule to refer risky cases to an orthodontist.

## Research Questions
- **RQ-01:** How accurately do predicted landmarks yield ANB angle and skeletal class compared to expert labels?
- **RQ-02:** How much do landmark, ANB, and class outputs vary across repeated training runs (different seeds)?
- **RQ-03:** How do outputs change under domain shift on **ISBI 2015** and **PKU**?
- **RQ-04:** Can an uncertainty score identify likely errors and improve accuracy by referring them to a human?

## Progress Snapshot (FYP-I)
- Trained **3 model variants × 3 random seeds (9 runs)** on **700** Aariz training X-rays; tested on **150** unseen images.
- Average landmark error: **~1.8 mm**.
- Skeletal class accuracy: **~83%** (ANB-loss variant) vs **~71%** (baseline), with higher run-to-run consistency.
- Referral rule: **~1 in 4** uncertain cases referred to a clinician; **~94 in 100** auto-analysed cases classified correctly.

## Scope & Disclaimer
- Experimental academic decision-support software — **not a certified medical device** and not clinically trialled.
- Primary dataset: **Aariz** (1,000 cephalograms, 7 imaging devices); 150-image test results are preliminary.
- Skeletal class is derived solely from ANB cut-offs on expert-labelled landmarks.
- External testing (**ISBI 2015**, **PKU**) and the interactive clinician UI are planned for **FYP-II**.

## Report Structure
- **Ch. 1:** Introduction | **Ch. 2:** Literature Review | **Ch. 3:** Problem Definition & Methodology | **Ch. 4:** Design & Architecture
- **Ch. 5:** Implementation *(FYP-II)* | **Ch. 6:** Results & Discussion *(FYP-II)*
