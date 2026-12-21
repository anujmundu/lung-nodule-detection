# Chapter 6: Failure Case Analysis

## 6.1 Overview (CT and CXR Failure Modes)

Error analysis covers both **full-slice thoracic CT generalization (`CASP-LUNA16-640`)**—placed first—and the **in-domain CXR failure categorization (`CASP-X` on `X-Nodule`)**.

---

## 6.2 Full-Slice Thoracic CT Failure Analysis (`CASP-LUNA16-640`)

Evaluated at `640×640`, `conf=0.25`, `NMS IoU=0.45`, and `match IoU=0.50`:

| Dataset | Outcome Breakdown | Primary Observed Failure Modes |
| :--- | :--- | :--- |
| **Held-Out LUNA16 Test (`216` slices, `175` nodules)** | `CASP` scratch (`0.515` @`lr0=0.1` → `0.660` @`lr0=0.01`); **`CASP-X → LUNA16`: `0.773 mAP@0.5`** (`P=0.779`, `R=0.764`) | Sub-centimeter low-contrast parenchymal foci vs. dense vascular cross-sections (`42` negative slices tested). |
| **Zero-Shot `Lung-PET-CT-Dx` (`1,200` slices, `1,214` nodules)** | Scratch `CASP`: `103` (`lr0=0.1`) / `126` (`lr0=0.01`) TP; **`CASP-X → LUNA16`: `214 TP / 373 FP / 1,000 FN`** (`P=0.3646`, `R=0.1763`, `F1=0.2376`) | **Scale mismatch on large tumor masses**: `LUNA16` trains primarily on small pulmonary nodules, so large invasive masses (e.g., `Lung_Dx-A0040`, see [`lung_pet_ct_detections.png`](../evaluation_results/casp_luna16_640/lung_pet_ct_detections.png)) can be missed even when adjacent nodules match at `IoU=0.85`; transfer from `CASP-X` doubled true-positive recall (`103 → 214 TP`). |
| **Zero-Shot `IQ-OTHNCCD` Normal (`416` slices)** | `CASP-X → LUNA16`: `361 TN / 55 FP` (**`86.78%` Specificity**, `13.22%` FAR; vs. `84.13%` / `66 FP` for `Baseline-X → LUNA16`) | Dense hilar/mediastinal or apical fibrotic vascular structures triggering occasional high-confidence false alarms (e.g., `Normal case (212)`, `Conf=0.73` in [`iq_othnccd_normal_checks.png`](../evaluation_results/casp_luna16_640/iq_othnccd_normal_checks.png)). |

---

## 6.3 X-Nodule Test Failure Categorization (`CASP-X`)

Evaluated across `201` positive test radiographs containing `755` ground-truth nodules (`0` healthy negative-control images in the X-Nodule test split) using Hungarian matching ($\text{IoU} \ge 0.50$):

| Category | Count | Percentage | Definition |
| :--- | :---: | :---: | :--- |
| **Correct Detections (TP)** | 738 | **97.7%** | Matched ground truth ($\text{IoU} \ge 0.50$) |
| **Misaligned Detections (MIS)** | 11 | **1.5%** | Localized near target ($0.10 < \text{IoU} < 0.50$) |
| **False Negatives (FN)** | 6 | **0.8%** | Missed nodule ($\text{IoU} \le 0.10$) |
| **False Positives (FP)** | 0 | **0.0%** | On the `201` positive X-Nodule test split *(external `VinDr-CXR` yields `1,008` FPs for `CASP-X`)* |
| **Total Test Nodules** | **755** | **100.0%** | — |

### 6.3.1 Exhaustive X-Nodule False Negatives (`6` Cases)
| Image ID | Nodule Size (px) | Anatomical Location | Contrast | Root Cause |
| :--- | :---: | :--- | :--- | :--- |
| `00018003_002.jpg` | 3 px | Peripheral | Low | Extremely small target ($<5\text{ px}$) |
| `00019643_013.jpg` | 4 px | Central | Very Low | Small size + faint contrast |
| `00019682_000.jpg` | 3 px | Subpleural | Low | Subpleural border obscuration |
| `00022065_010.jpg` | 4 px | Peripheral | Medium | Rib shadow overlap |
| `00024313_002.jpg` | 3 px | Central | Low | Extremely small target ($<5\text{ px}$) |
| `00025448_001.jpg` | 5 px | Peripheral | Low | Lung boundary placement |

### 6.3.2 Exhaustive X-Nodule Spatial Misalignments (`11` Cases)
| Image ID | Best IoU | Primary Cause | Secondary Cause |
| :--- | :---: | :--- | :--- |
| `00004523_012.jpg` | 0.42 | Irregular Shape | Spiculated margins |
| `00008008_021.jpg` | 0.38 | Boundary Location | Costal margin proximity |
| `00008897_002.jpg` | 0.45 | Irregular Shape | Spiculated margins |
| `00010980_000.jpg` | 0.35 | Boundary Location | Subpleural position |
| `00012973_008.jpg` | 0.41 | Boundary Location | Rib overlap |
| `00014274_008.jpg` | 0.39 | Low Contrast | Faint density gradient |
| `00015268_000.jpg` | 0.36 | Small Size | Boundary location |
| `00015507_002.jpg` | 0.44 | Irregular Shape | Asymmetric borders |
| `00021086_008.jpg` | 0.40 | Boundary Location | Diaphragmatic edge |
| `00026478_003.jpg` | 0.43 | Irregular Shape | Spiculated margins |
| `00026545_000.jpg` | 0.37 | Boundary Location | Subpleural position |

---

## 6.4 Mitigation Roadmap

1. **Broaden CT Lesion-Scale Coverage (`CASP-LUNA16-640`)**: Initialize CT training from `CASP-X` or `CASP-NIH` weights (transfer learning) or include larger tumor masses to improve recall on external cohorts like `Lung-PET-CT-Dx` without sacrificing `86.78%` normal-CT specificity.
2. **Capture Sub-5px Nodules**: Scale resolution to `1024×1024` or add a `P2/4` high-resolution detection head.
3. **Reduce Boundary & Shape Errors**: Incorporate lung-field segmentation masks and oriented bounding boxes (OBB) for spiculated subpleural lesions.
