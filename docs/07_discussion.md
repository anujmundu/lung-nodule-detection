# Chapter 7: Discussion

## 7.1 Introduction

This chapter interprets the empirical findings across modalities—beginning with the **`CASP-LUNA16-640` full-slice CT experiment**—and evaluates the precision–recall–specificity trade-offs observed in zero-shot external validation, component ablations, comparisons with verified 2023–2026 baselines, and key study caveats.

---

## 7.2 Full-Slice vs. Patch-Based CT Detection (`CASP-LUNA16-640`)

1. **Why Patch Training Failed Externally (`0 TP`)**:
   - The earlier `256×256` LUNA16 patch model (`0.382 mAP@0.5` on cropped ROIs) learned only zoomed nodular neighborhoods. When tested on uncropped `Lung-PET-CT-Dx` hospital CT scans at `640×640` (or via `256×256` sliding windows), it emitted zero true positives (`conf=0.25`).
2. **How `lr0=0.01` Stabilization & Fair `2×2` Transfer Solved the Scratch Gap**:
   - Under `lr0=0.1` from scratch, `CASP-LUNA16-640` hit `NaN` losses at epochs `2, 3, 10, 29` and converged to `0.515` test `mAP@0.5` (`103 TP` on `Lung-PET-CT-Dx`, `86.78%` normal specificity), trailing scratch `Baseline YOLOv5s` (`0.703` test, `146 TP`, `90.14%` normal specificity).
   - Stabilizing SGD to **`lr0=0.01`** (`hyp.casp.lr001.yaml`) eliminated all `NaN` losses and boosted scratch `CASP` by **+14.5 pp** (`0.515 → 0.660` test `mAP@0.5`, `103 → 126 TP`).
   - Completing the fair **`2×2` transfer comparison** (`X-Nodule` initialization for both architectures at `lr0=0.01`) flipped the comparison cleanly in favor of `YOLOv5-CASP`: **`CASP-X → LUNA16-640`** reached **`0.773 mAP@0.5`** on held-out test (`0.774` val / `0.393` @0.5:0.95), **`214 TP`** (`0.3646` P, `0.1763` R, `0.2376` F1) on `Lung-PET-CT-Dx`, and **`86.78%` specificity** (`55 FP`) on `IQ-OTHNCCD`, outperforming paired **`Baseline-X → LUNA16-640`** (`0.764` test, `0.712` val, `202 TP` / `0.2333` F1, `84.13%` specificity / `66 FP`).
   - **Research takeaway:** Heavier attention + multi-scale capacity (`CBAM + ASPP + CoT3`, `11.88M` fused params vs. `7.01M`) suffers gradient instability under `lr0=0.1` random initialization on `<1,000` sparse slices, yet delivers superior localization, CT recall, and healthy-control specificity once stabilized (`lr0=0.01`) and pre-initialized (`CASP-X`).

---

## 7.3 Cross-Cohort Recall vs. Specificity Trade-Off

Comparing all `640×640` checkpoints on external cohorts reveals complementary operating profiles:

- **`CASP-LUNA16-640` (Balanced Full-Slice CT)**: Delivers genuine zero-shot CT lesion localization (`103 TP`, `0.1829` Precision, `0.6887` Mean IoU) alongside strong healthy-control restraint (`86.78%` specificity on `IQ-OTHNCCD`). Its lower recall (`0.0848`) on `Lung-PET-CT-Dx` stems from training from scratch on `985` LUNA16 slices skewed toward small nodules rather than large invasive masses.
- **`CASP-X` (`X-Nodule`)**: Achieves the highest zero-shot `Lung-PET-CT-Dx` recall (`0.3270`, `397 TP`, `F1=0.2540`), but generates substantial false alarms on normal CT scans (`37.50%` specificity, `62.50%` FAR).
- **`CASP-NIH` (`NIH CXR14` Transfer)**: Achieves the highest external precision on `VinDr-CXR` (`0.3037`, +87.0% relative over Baseline YOLOv5s `0.1624`) and highest normal-CT specificity on `IQ-OTHNCCD` (`92.07%`, `33 FP` vs. `256 FP` Baseline), at lower recall (`0.0318` CXR, `0.0321` CT).

---

## 7.4 Ablation Synergy & Comparison with 2023–2026 Methods

- **Module Synergy (`CBAM + ASPP + CoT3`)**: On LUNA16 CT patches, `ASPP` alone delivered `+15.9%` relative gain (`0.248` vs. `0.214`), whereas `CBAM` alone collapsed (`0.001 mAP@0.5`). Combining multi-scale dilated context (`ASPP`) with spatial/channel attention (`CBAM`) and static-plus-dynamic contextual reasoning (`CoT3`) raised patch accuracy to `0.382` (`+78.5%` relative) and enabled `0.515 mAP@0.5` on full slices.
- **Comparison with Baselines & Recent Literature**:
  - Beats `Baseline YOLOv5s` on LUNA16 patches (`0.382` vs. `0.214`), `X-Nodule` (`0.809` vs. `0.777`), `VinDr-CXR` precision (`0.3037` vs. `0.1624`), `Lung-PET-CT-Dx` recall (`0.3270` vs. `0.1631`), and `IQ-OTHNCCD` specificity (`92.07%` / `86.78%` vs. `38.46%`).
  - Matches `YOLOv8s` on `X-Nodule` (`0.809` vs. `0.807`) while substantially outperforming `YOLOv8s` (`0.158`) and `Faster R-CNN` (`0.000`) on small LUNA16 CT patches.
  - Addresses challenges highlighted in `NODE21` (Sogancioglu et al., 2024) and complements recent attention-based pulmonary detectors (`Ji et al., 2023`; `YOLOv8-BCD / Zhu et al., 2025`; `HARM-YOLO / Li et al., 2026`) while keeping real-time throughput (`70.98 FPS` on `256×256` RTX 3050 GPU).

---

## 7.5 Study Caveats & Scope Boundaries

1. **X-Nodule Positive-Only Test Split**: The `0.809 mAP@0.5` / `0 FP` X-Nodule test result spans `201` positive radiographs (`755` nodules, zero negative controls) from a single dataset; external evaluation on `VinDr-CXR` (which includes `200` normal controls) confirms that cross-institutional domain shift lowers absolute precision/recall.
2. **Synthetic MRI Scope**: The `56`-image synthetic MRI experiment (`0.615 mAP@0.5`) uses centered generated bounding boxes and is strictly a non-clinical pipeline check.
3. **Training Initialization & Single-Seed Runs**: `CASP-LUNA16-640` was trained from scratch (`weights=''`) for `100` epochs with `seed=0` (`batch=8`, `SGD lr0=0.1`); transfer-initializing from `CASP-X` or `CASP-NIH` and multi-seed averaging remain valuable next steps.
4. **Hardware Reporting Hygiene**: Reference runtime benchmarks (`70.98 FPS` GPU / `26.94 FPS` CPU on `256×256`) reflect the RTX 3050 / Ryzen 7 6800H workstation described in [`LNCS/main.tex`](../LNCS/main.tex) and [`overleaf/main.tex`](../overleaf/main.tex); `CASP-LUNA16-640` comparisons focus on accuracy and generalization metrics under identical hyperparameter settings (`batch=8, imgsz=640, SGD lr0=0.1, epochs=100`).
