# Chapter 5: Experimental Results and Ablation Analysis

## 5.1 Overview (Ordered by Priority)

Results are presented in the following strict order to keep full-slice CT, external validation, and earlier baselines clearly separated:
- **Section 5.2 (Primary Update)**: `CASP-LUNA16-640` Full-Slice Axial CT (`512×512` `-600/1500 HU` → `640×640`)
- **Section 5.3**: Zero-Shot External Cross-Cohort Generalization (`VinDr-CXR`, `Lung-PET-CT-Dx`, `IQ-OTHNCCD`)
- **Section 5.4**: Earlier LUNA16 `256×256` CT Patches & Component Ablation (`CBAM`, `ASPP`, `CoT3`)
- **Section 5.5**: Chest X-Ray Detection (`X-Nodule` & `NIH ChestX-ray14`)
- **Section 5.6**: Cross-Model Benchmarks, Synthetic MRI Check & Reference Throughput

---

## 5.2 Primary CT Study: `CASP-LUNA16-640` Full-Slice Axial CT (`lr0=0.01` & `2×2` Transfer Matrix)

Evaluated across `5` controlled runs on patient-disjoint `512×512` `-600/1500 HU` axial CT slices ([`data/luna16_full_slices.yaml`](../data/luna16_full_slices.yaml), `640×640`, `100` epochs, `batch=8`, `SGD`):

### 5.2.1 In-Domain Held-Out Full-Slice LUNA16 Results
| Model & Initialization | `lr0` | Val (`mAP@0.5` / `@0.5:0.95`) | Test Precision | Test Recall | **Test `mAP@0.5`** | Test `mAP@0.5:0.95` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`CASP` (Scratch)** | `0.1` *(NaNs)* | `0.475 / 0.236` | 0.523 | 0.503 | 0.515 | 0.268 |
| **`CASP` (Scratch)** | `0.01` *(stable)* | `0.586 / 0.292` | 0.651 | 0.585 | 0.660 | 0.327 |
| **`Baseline YOLOv5s` (Scratch)** | `0.1` | `0.677 / 0.349` | 0.704 | 0.691 | 0.703 | 0.358 |
| **`Baseline-X → LUNA16` (Transfer)** | `0.01` | `0.712 / 0.372` | 0.771 | 0.703 | 0.764 | **0.359** |
| **`CASP-X → LUNA16` (Transfer)** | `0.01` | **`0.774 / 0.393`** | **0.779** | **0.764** | **0.773** | 0.350 |

- Stabilizing `lr0` from `0.1` to `0.01` ([`hyp.casp.lr001.yaml`](../data/hyp.casp.lr001.yaml)) eliminated all `NaN` losses and boosted scratch `CASP` by **+14.5 pp** (`0.515 → 0.660`). Under fair `X-Nodule` transfer initialization, **`CASP-X → LUNA16-640`** beat `Baseline-X → LUNA16-640` (`0.773` vs. `0.764` test; `0.774` vs. `0.712` val; `+6.1 pp` test Recall).

### 5.2.2 Zero-Shot External CT Performance (Full-Slice Models vs. Earlier `256×256` Patches)
| Model | `Lung-PET-CT-Dx` (`1,200` CT slices) | `IQ-OTHNCCD` Normal (`416` CT slices) |
| :--- | :--- | :--- |
| **`CASP-LUNA16` (`256×256` Patches)** | `0 TP` (complete failure at `conf=0.25`, full-slice & tiled) | Not evaluated (failed on uncropped slices) |
| **`CASP-LUNA16-640` (Scratch, `lr0=0.1`)** | `103 TP / 460 FP / 1,111 FN` (`P=0.1829`, `R=0.0848`, `F1=0.1159`, `Mean IoU=0.6887`) | `Specificity = 0.8678` (`86.78%`), `FAR = 0.1322` (`55 FP`) |
| **`CASP-LUNA16-640` (Scratch, `lr0=0.01`)** | `126 TP / 489 FP / 1,088 FN` (`P=0.2049`, `R=0.1038`, `F1=0.1378`, **`Mean IoU=0.6919`**) | `Specificity = 0.8101` (`81.01%`), `FAR = 0.1899` (`79 FP`) |
| **`Baseline YOLOv5s-LUNA16-640` (Scratch)** | `146 TP / 363 FP / 1,068 FN` (`P=0.2868`, `R=0.1203`, `F1=0.1695`, `Mean IoU=0.6885`) | **`Specificity = 0.9014`** (`90.14%`), **`FAR = 0.0986`** (`41 FP`) |
| **`Baseline-X → LUNA16-640` (Transfer)** | `202 TP / 316 FP / 1,012 FN` (**`P=0.3900`**, `R=0.1664`, `F1=0.2333`, `Mean IoU=0.6825`) | `Specificity = 0.8413` (`84.13%`), `FAR = 0.1587` (`66 FP`) |
| **`CASP-X → LUNA16-640` (Transfer)** | **`214 TP / 373 FP / 1,000 FN`** (`P=0.3646`, **`R=0.1763`**, **`F1=0.2376`**, `Mean IoU=0.6828`) | **`Specificity = 0.8678`** (`86.78%`), `FAR = 0.1322` (`55 FP`) |

Visual examples and curves are saved in [`evaluation_results/casp_luna16_640/`](../evaluation_results/casp_luna16_640/):
- [`figure_ct_comparison_casp_luna16.png`](../evaluation_results/casp_luna16_640/figure_ct_comparison_casp_luna16.png)
- [`luna16_test_detections.png`](../evaluation_results/casp_luna16_640/luna16_test_detections.png)
- [`lung_pet_ct_detections.png`](../evaluation_results/casp_luna16_640/lung_pet_ct_detections.png)
- [`iq_othnccd_normal_checks.png`](../evaluation_results/casp_luna16_640/iq_othnccd_normal_checks.png)

---

## 5.3 Zero-Shot External Cross-Cohort Generalization (`640×640`, `conf=0.25`, `match IoU=0.50`)

Evaluated across `VinDr-CXR` (`1,026` CXRs, `2,578` boxes), `Lung-PET-CT-Dx` (`1,200` CT slices, `1,214` boxes), and `IQ-OTHNCCD` (`416` Normal CT slices):

| Cohort (`n`) | Model | Precision | Recall | F1 | Mean IoU | Specificity | FAR | TP / FP / FN |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Lung-PET-CT-Dx (1,200)** | **`CASP-LUNA16-640`** | 0.1829 | 0.0848 | 0.1159 | 0.6887 | — | — | `103 / 460 / 1111` |
| Lung-PET-CT-Dx (1,200) | `CASP-X` | 0.2076 | **0.3270** | **0.2540** | **0.6947** | — | — | `397 / 1515 / 817` |
| Lung-PET-CT-Dx (1,200) | `CASP-NIH` | **0.2229** | 0.0321 | 0.0562 | **0.6947** | — | — | `39 / 136 / 1175` |
| Lung-PET-CT-Dx (1,200) | `Baseline YOLOv5s` | 0.1692 | 0.1631 | 0.1661 | 0.6499 | — | — | `198 / 972 / 1016` |
| **IQ-OTHNCCD Normal (416)** | **`CASP-LUNA16-640`** | — | — | — | — | 0.8678 | 0.1322 | `FP = 55` |
| IQ-OTHNCCD Normal (416) | `CASP-NIH` | — | — | — | — | **0.9207** | **0.0793** | `FP = 33` |
| IQ-OTHNCCD Normal (416) | `Baseline YOLOv5s` | — | — | — | — | 0.3846 | 0.6154 | `FP = 256` |
| IQ-OTHNCCD Normal (416) | `CASP-X` | — | — | — | — | 0.3750 | 0.6250 | `FP = 260` |
| **VinDr-CXR (1,026)** | **`CASP-NIH`** | **0.3037** | 0.0318 | 0.0576 | **0.6646** | — | — | `82 / 188 / 2496` |
| VinDr-CXR (1,026) | `CASP-X` | 0.1628 | 0.0760 | 0.1036 | 0.6426 | — | — | `196 / 1008 / 2382` |
| VinDr-CXR (1,026) | `Baseline YOLOv5s` | 0.1624 | **0.0931** | **0.1183** | 0.6316 | — | — | `240 / 1238 / 2338` |

---

## 5.4 Earlier LUNA16 `256×256` CT Patches & Module Ablation Study

Controlled ablations on the `92`-patch held-out LUNA16 CT patch test set:

| Variant | Architecture Components | mAP@0.5 | Precision | Recall | F1-Score | $\Delta$ vs. Baseline |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline YOLOv5s** | Standard CSPDarknet + SPPF | 0.214 | 0.289 | 0.385 | 0.330 | — |
| **+ CBAM only** | Attention refinement alone | 0.001 | 0.001 | 0.264 | — | **-99.5%** |
| **+ CoT3 only** | Contextual transformer alone | 0.205 | 0.202 | 0.341 | — | -4.2% |
| **+ ASPP only** | Multi-scale dilated convs alone | 0.248 | 0.341 | 0.429 | — | **+15.9%** |
| **Full YOLOv5-CASP** | CBAM + ASPP + CoT3 | **0.382** | **0.492** | **0.527** | **0.509** | **+78.5%** |

*(With Test-Time Augmentation on patches, mAP@0.5 measured `0.376` vs. `0.382` single-pass.)*

---

## 5.5 Chest X-Ray Detection (`X-Nodule` & `NIH ChestX-ray14`, `640×640`)

| Dataset | Model | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | F1-Score | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **X-Nodule** | Baseline YOLOv5s (Retrained) | 0.777 | — | 0.722 | 0.732 | 0.727 | Peak validation mAP@0.5 = `0.799` |
| **X-Nodule** | YOLOv8s | 0.807 | — | 0.752 | **0.739** | 0.745 | Strongest recall on X-Nodule |
| **X-Nodule** | **`CASP-X` (YOLOv5-CASP)** | **0.809** | **0.467** | **0.792** | 0.708 | **0.748** | `738 TP / 6 FN / 11 MIS / 0 FP` (`201` pos images) |
| **NIH CXR14** | Scratch (`320×320`) | 0.0487 | 0.0178 | — | — | — | Fails without pretraining |
| **NIH CXR14** | **`CASP-NIH` (`CASP-TL`, `640×640`)** | **0.644** | **0.431** | 0.627 | 0.677 | 0.651 | Transfer-learned from `CASP-X` |

---

## 5.6 Cross-Architecture Benchmark, Synthetic MRI Check & Reference Speed

### 5.6.1 Cross-Model Comparison
| Model | LUNA16 Full CT (`640`) | LUNA16 Patches (`256`) | X-Nodule CXR (`640`) |
| :--- | :---: | :---: | :---: |
| **Baseline YOLOv5s** | 0.703 *(scratch)* / 0.764 *(transfer)* | 0.214 | 0.777 |
| **YOLOv8s** | — | 0.158 | 0.807 |
| **Faster R-CNN (MobileNetV2)** | — | 0.000 | — |
| **YOLOv5-CASP (Proposed)** | 0.660 *(lr0=0.01 scratch)* / **0.773 *(transfer)*** | **0.382** | **0.809** |

### 5.6.2 Synthetic MRI Pipeline Check (Non-Clinical)
- **MRI Synthetic Detection (`56` images, centered synthetic boxes)**: `0.615 mAP@0.5`, `0.575` Precision, `0.750` Recall (`0.652` F1). Verified strictly as a multi-modality execution check.

### 5.6.3 Reference Inference Speed (`256×256` Benchmark, RTX 3050 Workstation)
| Hardware Target | Frames Per Second (FPS) | Latency (ms) |
| :--- | :---: | :---: |
| **NVIDIA RTX 3050 Laptop GPU** | **70.98 FPS** | 14.08 ms |
| **AMD Ryzen 7 6800H CPU** | **26.94 FPS** | 37.11 ms |
