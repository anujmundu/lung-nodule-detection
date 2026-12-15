# Master Project Dossier: YOLOv5-CASP Multi-Modal Lung Nodule Detection

**Project**: Automated Multi-Modal Lung Nodule Detection using YOLOv5-CASP  
**Workstation**: PulmoScan-CASP Clinical PACS CADx Workstation  
**Author**: Anuj Mundu  
**Institution**: Department of Computer Applications, Maulana Azad National Institute of Technology (MANIT), Bhopal, India  
**Updated**: December 2026  

---

## Table of Contents
1. [Executive Summary](#1-executive-summary)
2. [Primary CT Study (Track 1): `CASP-LUNA16-640` Full-Slice Axial CT](#2-primary-ct-study-track-1-casp-luna16-640-full-slice-axial-ct)
3. [Zero-Shot Multi-Modal External Validation (Track 2)](#3-zero-shot-multi-modal-external-validation-track-2)
4. [Earlier In-Domain Baselines & Ablations (Track 3)](#4-earlier-in-domain-baselines--ablations-track-3)
5. [Algorithmic Formulation (YOLOv5-CASP)](#5-algorithmic-formulation-yolov5-casp)
6. [System Workflow & Frontend-to-Backend Architecture](#6-system-workflow--frontend-to-backend-architecture)
7. [Generated Figures & Repository Index](#7-generated-figures--repository-index)

---

## 1. Executive Summary

This master dossier consolidates all verified experiments, datasets, model formulations, and clinical workstation engineering for **YOLOv5-CASP**. To avoid mixing the newer full-slice CT model with earlier cropped-patch or radiograph experiments, findings are ordered starting with the **`CASP-LUNA16-640` full-slice CT pipeline**:

1. **Primary CT Upgrade (`CASP-LUNA16-640` Series, Full Axial Slices)**:
   - Evaluated `YOLOv5-CASP` (`11.88M` fused params, `19.7 GFLOPs`) vs. paired `Baseline YOLOv5s` (`7.01M` fused params, `15.8 GFLOPs`) across a controlled `2×2` + learning-rate study on `512×512` `-600/1500 HU` full axial LUNA16 slices (patient-disjoint `985` train / `232` val / `216` test, `640×640`, `100` epochs).
   - Stabilizing SGD from `lr0=0.1` (`NaN` losses, `0.515 mAP@0.5`) to `lr0=0.01` (`hyp.casp.lr001.yaml`, zero `NaN`s) boosted scratch `CASP` to **`0.660 mAP@0.5`**.
   - With fair `X-Nodule` transfer initialization, **`CASP-X → LUNA16-640`** reached **`0.773 mAP@0.5`** (`0.779` Precision, `0.764` Recall) on held-out LUNA16 test (`0.774` val / `0.393` @0.5:0.95), **`214 TP` (`0.2376` F1, `0.3646` P)** on zero-shot `Lung-PET-CT-Dx`, and **`86.78%` normal-CT specificity** (`55 FP`) on `IQ-OTHNCCD`—surpassing paired `Baseline-X → LUNA16-640` (`0.764` test, `0.712` val, `202 TP`, `84.13%` specificity).
2. **Zero-Shot External Generalizability Across Modalities (`VinDr-CXR`, `Lung-PET-CT-Dx`, `IQ-OTHNCCD`)**:
   - At `640×640` (`conf=0.25`, `match IoU=0.50`), `CASP-NIH` improved `VinDr-CXR` precision from `0.1624` to **`0.3037`** (+87.0% relative) and reached **`92.07%` specificity** on `IQ-OTHNCCD` Normal CT controls (vs. `38.46%` Baseline YOLOv5s).
   - `CASP-X` doubled zero-shot `Lung-PET-CT-Dx` recall from `0.1631` to **`0.3270`** (`397 TP`), trading off lower normal-CT specificity (`37.50%`).
3. **In-Domain Baselines & Ablation Foundations**:
   - `CASP-X` reached **`0.809 mAP@0.5`** (`738 TP / 6 FN / 11 MIS / 0 FP` across `201` positive X-Nodule test images vs. `0.777` retrained Baseline YOLOv5s); `CASP-NIH` reached **`0.644 mAP@0.5`** (`0.431 mAP@0.5:0.95`); `LUNA16 256×256 patches` reached **`0.382 mAP@0.5`** vs. `0.214` Baseline YOLOv5s (+78.5% relative).
4. **Clinical PACS Workstation**:
   - Streamlit workstation ([`app.py`](../app.py)) and FastAPI service ([`app_api.py`](../app_api.py)) supporting Lung-RADS™ triage, Gaussian attention overlays, metric calipers, and PDF report export.

---

## 2. Primary CT Study (Track 1): `CASP-LUNA16-640` Full-Slice Axial CT

### Why Full-Slice CT Replaced Cropped Patches for Generalization
Earlier LUNA16 experiments trained `YOLOv5-CASP` on zoomed `256×256` nodule-centered crops (`0.382 mAP@0.5` in-domain). When evaluated on full uncropped hospital CT slices in `Lung-PET-CT-Dx`, that `256×256` patch checkpoint produced **`0 TP`** at `conf=0.25` (both full-slice `640×640` and `256×256` tiled inference) because it had never seen whole-thorax anatomical scale or normal background parenchyma.

### Full-Slice Data Extraction & Patient-Disjoint Split
Using [`src/prepare_luna16_slices.py`](../src/prepare_luna16_slices.py), raw 3-D `.mhd/.raw` volumes from `data/raw` (`subset0`–`subset9`, `601` annotated scans, `1,186` nodules in `annotations.csv`) were converted into `512×512` 2-D axial slices with clinical pulmonary windowing (`WL = -600 HU`, `WW = 1500 HU`, clipped to `[-1350, +150] HU`):

| Split | Total Slices | Positive Slices | Negative Controls | Annotated Nodules | Patient (`seriesuid`) Leakage |
| --- | ---: | ---: | ---: | ---: | --- |
| **Train** | 985 | 816 | 169 | 822 | 0 |
| **Validation** | 232 | 186 | 46 | 189 | 0 |
| **Held-Out Test** | 216 | 174 | 42 | 175 | 0 |
| **Total** | **1,433** | **1,176** | **257** | **1,186** | **Strict patient split (70/15/15)** |

- Configuration: [`data/luna16_full_slices.yaml`](../data/luna16_full_slices.yaml)
- Training recipe: `yolov5s-casp.yaml`, `weights=''`, `imgsz=640`, `batch_size=8`, `epochs=100`, `optimizer=SGD`, `lr0=0.1`, `lrf=0.01`, `momentum=0.937`, `weight_decay=0.0005`, `seed=0` ([`hyp.casp.yaml`](../data/hyp.casp.yaml), [`opt.yaml`](../yolov5/runs/train/casp_luna16_full_slices_run/opt.yaml)).

### Controlled `2×2` + LR Stabilization Results on `luna16_full_slices` (`640×640`, `100` Epochs)

| Model & Initialization | `lr0` | LUNA16 Val (`mAP@0.5` / `@0.5:0.95`) | LUNA16 Held-Out Test (`P` / `R` / **`mAP@0.5`** / `@0.5:0.95`) | `Lung-PET-CT-Dx` (`P` / `R` / **`F1`** / `TP`) | `IQ-OTHNCCD` Normal (**`Spec`** / `FAR` / `FP`) |
| --- | :---: | :---: | :---: | :---: | :---: |
| **`CASP` (Scratch)** | `0.1` *(NaNs)* | `0.475 / 0.236` | `0.523 / 0.503 / 0.515 / 0.268` | `0.1829 / 0.0848 / 0.1159` (`103 TP`) | `0.8678 / 0.1322` (`55 FP`) |
| **`CASP` (Scratch)** | `0.01` *(stable)* | `0.586 / 0.292` | `0.651 / 0.585 / 0.660 / 0.327` | `0.2049 / 0.1038 / 0.1378` (`126 TP`) | `0.8101 / 0.1899` (`79 FP`) |
| **`Baseline YOLOv5s` (Scratch)** | `0.1` | `0.677 / 0.349` | `0.704 / 0.691 / 0.703 / 0.358` | `0.2868 / 0.1203 / 0.1695` (`146 TP`) | **`0.9014 / 0.0986` (`41 FP`)** |
| **`Baseline-X → LUNA16` (Transfer)** | `0.01` | `0.712 / 0.372` | `0.771 / 0.703 / 0.764 / 0.359` | **`0.3900`** / `0.1664 / 0.2333` (`202 TP`) | `0.8413 / 0.1587` (`66 FP`) |
| **`CASP-X → LUNA16` (Transfer)** | `0.01` | **`0.774 / 0.393`** | **`0.779 / 0.764 / 0.773`** `/ 0.350` | `0.3646` / **`0.1763 / 0.2376` (`214 TP`)** | **`0.8678 / 0.1322` (`55 FP`)** |

> **Key Controlled Finding:** Under unstable `lr0=0.1` from scratch (`NaN` losses at epochs 2, 3, 10, 29), `CASP` (`0.515`) lagged `Baseline YOLOv5s` (`0.703`). Stabilizing `lr0=0.01` lifted scratch `CASP` to `0.660`, and under fair `X-Nodule` transfer initialization, **`CASP-X → LUNA16-640` (`0.773` test, `0.774` val, `214 TP`, `86.78%` normal specificity) outperforms paired `Baseline-X → LUNA16-640` (`0.764` test, `0.712` val, `202 TP`, `84.13%` specificity)** across held-out LUNA16, external CT recall/F1, and healthy-control specificity.

Visual outputs and training curves are archived in [`evaluation_results/casp_luna16_640/`](../evaluation_results/casp_luna16_640/) (generated via [`src/save_casp_luna16_images.py`](../src/save_casp_luna16_images.py)).

---

## 3. Zero-Shot Multi-Modal External Validation (Track 2)

### Dataset Auditing & Storage Architecture (`D:\data\`)
To validate cross-institutional generalizability across scanners and imaging modalities, three external cohorts were formatted on secondary storage (`D:\data\`) and indexed via `data/external_*.yaml`, while non-localized classification datasets (`chest-xray-pneumonia`, `effecientnetb3-chest-ct-scan`) were rejected:
1. **VinDr-CXR (CXR)**: `1,026` hospital radiographs (`826` Nodule/Mass positive + `200` normal controls, `2,578` radiologist boxes).
2. **Lung-PET-CT-Dx (CT)**: `1,200` clinical CT slices (`-600/1500 HU` windowed, `1,214` XML-matched clinical boxes).
3. **IQ-OTHNCCD (Normal CT Controls)**: `416` confirmed healthy normal CT slices (used strictly for specificity/FAR, since the 681 pathological slices carry placeholder centered boxes).

### Combined External Benchmark Table (`640×640`, `conf=0.25`, `NMS IoU=0.45`, `match IoU=0.50`)
| Cohort (`n`) | Model | Precision | Recall | F1 | Mean IoU | Specificity | FAR | TP / FP / FN |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Lung-PET-CT-Dx (1,200)** | **`CASP-LUNA16-640` (CT Full-Slice)** | 0.1829 | 0.0848 | 0.1159 | 0.6887 | — | — | `103 / 460 / 1111` |
| Lung-PET-CT-Dx (1,200) | `CASP-X` (`X-Nodule`) | 0.2076 | **0.3270** | **0.2540** | **0.6947** | — | — | `397 / 1515 / 817` |
| Lung-PET-CT-Dx (1,200) | `CASP-NIH` (`CXR14`) | **0.2229** | 0.0321 | 0.0562 | **0.6947** | — | — | `39 / 136 / 1175` |
| Lung-PET-CT-Dx (1,200) | `Baseline YOLOv5s` | 0.1692 | 0.1631 | 0.1661 | 0.6499 | — | — | `198 / 972 / 1016` |
| **IQ-OTHNCCD Normal (416)** | **`CASP-LUNA16-640` (CT Full-Slice)** | — | — | — | — | 0.8678 | 0.1322 | `FP = 55` |
| IQ-OTHNCCD Normal (416) | `CASP-NIH` (`CXR14`) | — | — | — | — | **0.9207** | **0.0793** | `FP = 33` |
| IQ-OTHNCCD Normal (416) | `Baseline YOLOv5s` | — | — | — | — | 0.3846 | 0.6154 | `FP = 256` |
| IQ-OTHNCCD Normal (416) | `CASP-X` (`X-Nodule`) | — | — | — | — | 0.3750 | 0.6250 | `FP = 260` |
| **VinDr-CXR (1,026)** | **`CASP-NIH` (`CXR14`)** | **0.3037** | 0.0318 | 0.0576 | **0.6646** | — | — | `82 / 188 / 2496` |
| VinDr-CXR (1,026) | `CASP-X` (`X-Nodule`) | 0.1628 | 0.0760 | 0.1036 | 0.6426 | — | — | `196 / 1008 / 2382` |
| VinDr-CXR (1,026) | `Baseline YOLOv5s` | 0.1624 | **0.0931** | **0.1183** | 0.6316 | — | — | `240 / 1238 / 2338` |

*(Reproducible script: [`src/evaluate_external.py`](../src/evaluate_external.py); baseline 9-row CSV: [`evaluation_results/external_validation_metrics.csv`](../evaluation_results/external_validation_metrics.csv); CT 4-model chart: [`evaluation_results/casp_luna16_640/figure_ct_comparison_casp_luna16.png`](../evaluation_results/casp_luna16_640/figure_ct_comparison_casp_luna16.png).)*

---

## 4. Earlier In-Domain Baselines & Ablations (Track 3)

| Dataset / Study | Model | Input Size | mAP@0.5 | Precision | Recall | F1 | Caveat / Scope |
| --- | --- | :---: | :---: | :---: | :---: | :---: | --- |
| **LUNA16 Patches** | Baseline YOLOv5s | `256×256` | 0.214 | 0.289 | 0.385 | 0.330 | Zoomed ROI crops (`92` test patches) |
| LUNA16 Patches | YOLOv8s | `256×256` | 0.158 | 0.225 | 0.297 | 0.256 | Degrades on tiny patches |
| LUNA16 Patches | `+CBAM` only | `256×256` | 0.001 | 0.001 | 0.264 | — | Attention collapse without multi-scale base |
| LUNA16 Patches | `+CoT3` only | `256×256` | 0.205 | 0.202 | 0.341 | — | Slight drop standalone |
| LUNA16 Patches | `+ASPP` only | `256×256` | 0.248 | 0.341 | 0.429 | — | Strongest single module (+15.9% rel.) |
| **LUNA16 Patches** | **YOLOv5-CASP (Full)** | `256×256` | **0.382** | **0.492** | **0.527** | **0.509** | **+78.5% rel. gain; superseded by `CASP-LUNA16-640` for full slices** |
| **X-Nodule (CXR)** | YOLOv5s (Retrained) | `640×640` | 0.777 | 0.722 | 0.732 | 0.727 | Peak val `0.799`; `201` positive test images |
| X-Nodule (CXR) | YOLOv8s | `640×640` | 0.807 | 0.752 | **0.739** | 0.745 | Strong CXR baseline |
| **X-Nodule (CXR)** | **`CASP-X` (YOLOv5-CASP)** | `640×640` | **0.809** | **0.792** | 0.708 | **0.748** | `738 TP / 6 FN / 11 MIS / 0 FP`; `0` negative controls in test split |
| **NIH CXR14** | **`CASP-NIH` (CASP-TL)** | `640×640` | **0.644** | 0.627 | 0.677 | 0.651 | Transfer-learned from `CASP-X`; `0.431` mAP@0.5:0.95 |
| **MRI Synthetic** | YOLOv5-CASP (Check) | `640×640` | 0.615 | 0.575 | 0.750 | 0.652 | `56` images (`40/16`) with centered synthetic boxes; pipeline check only |

*(Reference RTX 3050 Laptop GPU latency on `256×256` inputs: `70.98 FPS` / `14.08 ms`; AMD Ryzen 7 6800H CPU: `26.94 FPS` / `37.11 ms`.)*

---

## 5. Algorithmic Formulation (YOLOv5-CASP)

1. **CLAHE & Letterboxing**: Luminance-channel CLAHE (`8×8` tile grid, $\beta_{\text{clip}}=2.0$) followed by stride-32 aspect-preserving letterboxing and $[0, 1]$ normalization.
2. **CBAM (`layers 3, 6, 9, 17, 22, 26`)**: Sequential channel attention ($\text{MLP}(\text{AvgPool})+\text{MLP}(\text{MaxPool})$) and $7\times7$ spatial attention gating.
3. **CoT3 (`layers 11, 29`)**: Contextual Transformer replacing terminal C3 blocks, fusing static $3\times3$ depthwise key context $\mathbf{K}_1$ with dynamic query–value attention $\mathbf{K}_2$.
4. **ASPP (`layer 12`)**: Replaces SPPF with 5 parallel branches ($1\times1$, dilated $3\times3$ with $d \in \{1, 3, 5, 7\}$, and global average pooling).
5. **Detection Head & Clinical Calipers**: 3-scale YOLO head ($P_3/8, P_4/16, P_5/32$), NMS ($\theta_{\text{iou}}=0.45$), metric diameter estimation ($D_{\text{mm}}=\sqrt{w\cdot h}\times S_{\text{pixel}}$), and Lung-RADS™ stratification.

---

## 6. System Workflow & Frontend-to-Backend Architecture

See [`system_workflow_and_architecture.md`](system_workflow_and_architecture.md) for full Mermaid architecture/sequence diagrams and details covering:
- **Direct Native Bridge ([`app.py`](../app.py))**: Streamlit workstation with `@st.cache_resource` VRAM caching, PACS windowing presets, Gaussian heatmaps, and ReportLab PDF export.
- **Microservice REST API ([`app_api.py`](../app_api.py) & [`docker-compose.yml`](../docker-compose.yml))**: FastAPI service on port `8000` (`/v1/predict`, `/v1/predict/visual`, `/v1/models`, `/health`) paired with Streamlit on port `8501`.

---

## 7. Generated Figures & Repository Index

| Category | Path | Description |
| --- | --- | --- |
| **Docs Index** | [`docs/README.md`](README.md) | Ordered navigation guide for `docs/` |
| **CT Full-Slice Pipeline** | [`src/prepare_luna16_slices.py`](../src/prepare_luna16_slices.py) | Extracts `512×512` `-600/1500 HU` slices into `data/luna16_full_slices/` |
| **`CASP-LUNA16-640` Weights** | [`best.pt`](../yolov5/runs/train/casp_luna16_full_slices_run/weights/best.pt) | 100-epoch `640×640` full-slice CT checkpoint |
| **`CASP-LUNA16-640` Figures** | [`evaluation_results/casp_luna16_640/`](../evaluation_results/casp_luna16_640/) | CT comparison chart, detection composites, and 9 training/test curves |
| **External Validation Script** | [`src/evaluate_external.py`](../src/evaluate_external.py) | Reproducible `640×640` benchmark runner across `D:\data\` |
| **External Metrics & Dashboard** | [`external_validation_metrics.csv`](../evaluation_results/external_validation_metrics.csv) & [`figure_external_validation_verified.png`](../evaluation_results/figure_external_validation_verified.png) | Verified 9-row external benchmark (`CASP-X`, `CASP-NIH`, `Baseline YOLOv5s`) |
| **Workstation & REST API** | [`app.py`](../app.py), [`app_api.py`](../app_api.py) | Streamlit CADx UI and FastAPI endpoints |
| **Architecture & Modules** | [`yolov5/models/yolov5s-casp.yaml`](../yolov5/models/yolov5s-casp.yaml), [`custom_modules.py`](../custom_modules.py) | 31-layer config (`151` layers fused, `11.88M` params) and CBAM/ASPP/CoT3 code |
| **Manuscripts** | [`LNCS/main.tex`](../LNCS/main.tex), [`overleaf/main.tex`](../overleaf/main.tex) | Conference papers (currently reflecting the RTX 3050 baseline series) |
