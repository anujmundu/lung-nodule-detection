# Chapter 3: Materials and Methods

## 3.1 Overview

This chapter presents the datasets, CT Hounsfield Unit (HU) windowing and CXR preprocessing pipelines, data augmentations, baseline YOLOv5s architecture, and **YOLOv5-CASP** (`CBAM`, `ASPP`, `CoT3`) design. Datasets are ordered starting with the **LUNA16 full-slice CT benchmark (`CASP-LUNA16-640`)**, followed by external cohorts, earlier patch/CXR splits, and the non-clinical synthetic MRI pipeline check.

---

## 3.2 Datasets (Ordered Priority)

### 3.2.1 LUNA16 Full Axial CT Slices (`CASP-LUNA16-640` — Primary CT Dataset)
Extracted directly from `data/raw/` (`subset0`–`subset9`, `601` annotated scans, `1,186` radiologist-confirmed nodules $>3\text{ mm}$ in `annotations.csv`) using [`src/prepare_luna16_slices.py`](../src/prepare_luna16_slices.py):
- **Lung HU Windowing**: Raw 3-D `.mhd/.raw` voxel intensities calibrated to clinical pulmonary parenchymal windowing (`WL = -600 HU`, `WW = 1500 HU`, clipped to `[-1350, +150] HU`):
  $$I_{\text{norm}}(x,y) = \frac{\text{clip}(I(x,y), -1350, 150) + 1350}{1500} \times 255$$
- **Full-Slice Format**: Whole axial chest CT slices resized to `512×512` PNGs (preserving surrounding lung parenchyma, mediastinum, and thoracic boundary context) with normalized YOLO bounding boxes, trained at `640×640`.
- **Patient-Disjoint Split (`70 / 15 / 15` by `seriesuid`, zero patient leakage)** ([`data/luna16_full_slices.yaml`](../data/luna16_full_slices.yaml)):

| Subset | Total Slices | Positive Slices | Negative Control Slices | Annotated Nodules | Purpose |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Training** | 985 | 816 | 169 | 822 | Full-slice CT optimization |
| **Validation** | 232 | 186 | 46 | 189 | Checkpoint selection |
| **Held-Out Test** | 216 | 174 | 42 | 175 | Patient-disjoint evaluation |

---

### 3.2.2 External Zero-Shot Clinical Cohorts (`D:\data\`)
Three independent clinical cohorts are used strictly for zero-shot external validation (never seen during training) via [`src/evaluate_external.py`](../src/evaluate_external.py):

| Cohort | YAML Config | Modality | Images Evaluated | Ground Truth / Protocol |
| :--- | :--- | :--- | :---: | :--- |
| **Lung-PET-CT-Dx (TCIA)** | [`external_lung_pet_ct.yaml`](../data/external_lung_pet_ct.yaml) | Thoracic CT | 1,200 | `1,214` clinical XML-matched boxes (`-600/1500 HU` lung window) |
| **IQ-OTHNCCD (Normal)** | [`external_iq_othnccd.yaml`](../data/external_iq_othnccd.yaml) | Thoracic CT | 416 *(of 1,097)* | Empty-label Normal controls only (pathological slices carry dummy center boxes and are excluded) |
| **VinDr-CXR (VinBigData)** | [`external_vindr_cxr.yaml`](../data/external_vindr_cxr.yaml) | Chest X-Ray | 1,026 | `826` Nodule/Mass positive + `200` normal controls (`2,578` radiologist boxes) |

---

### 3.2.3 Earlier LUNA16 `256×256` CT Patches (Ablation & Historical Baseline)
Zoomed `256×256` nodule-centered CT patches (`607` patches total) used for controlled component ablations (`CBAM`, `ASPP`, `CoT3`):

| Subset | Images | Nodules | Purpose |
| :--- | :---: | :---: | :--- |
| **Training** | 424 | 424 | Patch-level optimization (`300` epochs) |
| **Validation** | 91 | 91 | Hyperparameter tuning |
| **Testing** | 92 | 92 | Ablation benchmarking |

---

### 3.2.4 X-Nodule Dataset (Chest Radiographs)
Comprises `2,015` frontal chest radiographs resized to `640×640`:

| Subset | Images | Nodules | Notes |
| :--- | :---: | :---: | :--- |
| **Training** | 1,411 | 4,996 | Model optimization (`CASP-X`) |
| **Validation** | 403 | 1,450 | Validation & tuning |
| **Testing** | 201 | 755 | All `201` test radiographs contain $\ge 1$ nodule (`0` healthy negative controls) |

---

### 3.2.5 NIH ChestX-ray14 Nodule Subset (Transfer Learning)
Filtered nodule cohort of `492` images (`164` images with valid YOLO boxes, `247` nodule instances) split into `115` training and `49` validation images at `640×640`, initialized via transfer learning from `CASP-X` (`CASP-NIH` / `CASP-TL`).

---

### 3.2.6 Synthetic MRI Check (Non-Clinical Pipeline Verification Only)
A `56`-image MRI subset (`40` train, `16` val at `640×640`) using automatically generated centered bounding boxes on cancer slices. Treated strictly as a software pipeline-execution check rather than clinical MRI validation.

---

## 3.3 Preprocessing & Augmentation Pipelines

1. **Letterbox Resizing & Normalization**: Stride-32 aspect-ratio preserving resizing with gray padding `(114, 114, 114)` to `640×640` (`CASP-LUNA16-640`, `CASP-X`, `CASP-NIH`, external cohorts, MRI check) or `256×256` (earlier CT patches), scaled to `[0.0, 1.0]`.
2. **CLAHE Contrast Enhancement**: Applied on chest radiographs across an `8×8` tile grid with clip limit `2.0` to improve nodule contrast against ribs and mediastinal structures.
3. **Training Augmentations (`hyp.casp.yaml`)**: Horizontal flip (`p = 0.5`), rotation (`±5°`), scaling (`±20%`), HSV jitter (`hsv_h = 0.015`, `hsv_s = 0.7`, `hsv_v = 0.4`), and mosaic augmentation (`1.0`).

---

## 3.4 Baseline YOLOv5s vs. YOLOv5-CASP Architecture

- **Baseline YOLOv5s**: CSPDarknet backbone, PAN neck, and 3-scale Detect head (`P3/8`, `P4/16`, `P5/32`), `7.02M` parameters and `15.85 GFLOPs` at `640×640`, using CIoU box loss, BCE objectness loss, and class loss.
- **YOLOv5-CASP Enhancements** ([`yolov5s-casp.yaml`](../yolov5/models/yolov5s-casp.yaml), `11.88M` fused params / `19.7 GFLOPs` at inference; `19.4M` / `25.7` unfused):
  1. **CBAM (`layers 3, 6, 9, 17, 22, 26`)**: Sequential Channel Attention (AvgPool + MaxPool shared MLP) and $7\times7$ Spatial Attention gating after C3 blocks.
  2. **CoT3 (`layers 11, 29`)**: Contextual Transformer replacing terminal C3 bottlenecks by fusing static $3\times3$ depthwise local key context $K_1$ with learned dynamic query–value guidance.
  3. **ASPP (`layer 12`)**: Replaces SPPF using 5 parallel branches ($1\times1$, dilated $3\times3$ convolutions with dilation rates $d \in [1, 3, 5, 7]$, and global average pooling) to preserve small-nodule spatial detail while capturing multi-scale context.
