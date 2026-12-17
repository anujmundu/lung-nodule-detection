# Chapter 2: Literature Review

## 2.1 Introduction

Automated computer-aided diagnosis (CAD) systems for pulmonary nodule detection have progressed from handcrafted morphological filters and support vector machines to one-stage deep convolutional detectors augmented with attention and multi-scale context modules. This chapter reviews classical CAD pipelines, CNN/YOLO foundations, attention and contextual reasoning modules, and verified 2023–2026 pulmonary nodule detection literature.

---

## 2.2 Classical Image Processing & Handcrafted CAD

- **Contrast Enhancement**: Global histogram equalization amplifies background noise in chest imaging. Pisano et al. (1998) introduced **CLAHE** (Contrast-Limited Adaptive Histogram Equalization), restricting noise amplification across localized tile grids.
- **Candidate Generation**: Laplacian of Gaussian (LoG) multi-scale blob detectors, circular template matching, and morphological top-hat filtering.
- **Handcrafted Features & Classifiers**: Intensity histograms, Gray-Level Co-occurrence Matrix (GLCM) texture descriptors, circularity/elongation geometry, and classification with SVMs, Random Forests, and kNN.
- **Key Limitation**: Handcrafted descriptors cannot reliably separate true focal nodules from overlapping rib crossings and pulmonary vessel bifurcations across diverse scanners.

---

## 2.3 Deep Convolutional & Radiograph Foundations

Deep CNN backbones replaced manual feature engineering:
- **ResNet (He et al., 2016)** introduced residual skip connections for stable deep feature hierarchies.
- **DenseNet (Huang et al., 2017)** maximized cross-layer feature reuse.
- **CheXNet (Rajpurkar et al., 2017)** and **CheXpert (Irvin et al., 2019)** demonstrated large-scale thoracic pathology classification on frontal radiographs, though image-level classifiers do not regress localized lesion bounding boxes.

---

## 2.4 Two-Stage vs. One-Stage Object Detectors

- **Two-Stage Detectors**: Faster R-CNN (Ren et al., 2015) uses a Region Proposal Network (RPN) before box refinement, offering high proposal precision at slower latency and reduced recall on very small low-contrast lesions in cropped patches.
- **One-Stage Detectors**: YOLO (Redmon et al., 2016), YOLOv4 (Bochkovskiy et al., 2020), and **YOLOv5 (Jocher, 2020)** formulate detection as direct multi-scale spatial regression over feature pyramids (`P3/8`, `P4/16`, `P5/32`), delivering real-time throughput suited to clinical PACS screening.

---

## 2.5 Attention, Multi-Scale Context & Contextual Transformers

1. **Channel & Spatial Attention**:
   - **Squeeze-and-Excitation (Hu et al., 2018)** learns global channel reweighting via pooled channel descriptors.
   - **CBAM (Woo et al., 2018)** cascades Channel Attention (combined AvgPool + MaxPool MLP) with Spatial Attention ($7\times7$ spatial gating) to suppress irrelevant anatomical backgrounds.
2. **Multi-Scale Pyramids & Dilated Context**:
   - **FPN (Lin et al., 2017)** and PANet fuse top-down semantic context with high-resolution bottom-up maps.
   - **ASPP (Chen et al., 2018)** replaces single-scale pooling with parallel atrous convolutions at multiple dilation rates plus global pooling, expanding receptive fields without extra spatial striding.
3. **Transformers & Contextual Attention**:
   - **ViT (Dosovitskiy et al., 2021)** and **DETR (Carion et al., 2020)** model long-range global context at higher compute and data requirements.
   - **Contextual Transformer / CoT (Li et al., 2023)** mines static $3\times3$ local key context before computing dynamic query–value attention, fitting naturally into CSP bottleneck blocks (`CoT3`).

---

## 2.6 Recent Pulmonary Nodule Detection Studies (2023–2026)

Recent verified peer-reviewed studies have targeted small-nodule bottlenecks across CT and chest radiographs:

1. **Improved YOLOv5s for Medical Nodules (Ji et al., 2023)**: Enhanced YOLOv5s feature fusion on LUNA16 CT scans, confirming that lightweight single-stage backbones benefit from multi-scale and attention modifications for small lesions.
2. **NODE21 Chest Radiograph Benchmark (Sogancioglu et al., 2024)**: Evaluated nodule detection and generation on chest X-rays, highlighting how rib overlap and low contrast continue to limit cross-institutional CXR sensitivity and precision.
3. **YOLOv8-BCD (Zhu et al., 2025)**: Combined super-resolution preprocessing with BiFormer sparse dynamic attention on YOLOv8 for real-time pulmonary nodule detection.
4. **HARM-YOLO (Li et al., 2026)**: Extended YOLOv10 with multi-dimensional receptive-field blocks and background attention to raise both sensitivity and specificity in lung cancer CT detection.

*(Full bibliographic entries, journal volumes, pages, and DOIs are maintained in [`../LNCS/references.bib`](../LNCS/references.bib).)*

---

## 2.7 Research Gaps Addressed by This Project

1. **Patch-Scale vs. Full-Slice CT Transfer Gap**: Prior CT patch detectors (`256×256`) can score reasonably on cropped ROIs yet emit zero detections on uncropped hospital CT scans (`Lung-PET-CT-Dx`), motivating **`CASP-LUNA16-640`** full-slice HU-windowed training (`512×512` → `640×640`).
2. **Synergistic Attention + Multi-Scale Ablation**: Isolated attention (`CBAM` alone) collapses on weak base features, whereas pairing `ASPP` multi-scale context with `CBAM` and `CoT3` delivers consistent gains.
3. **Zero-Shot External Generalizability & Healthy-Control Specificity**: Beyond single-source test sets (such as `X-Nodule`, which contains positive scans without healthy negative controls), models require explicit cross-hospital testing (`VinDr-CXR`, `Lung-PET-CT-Dx`) and false-alarm auditing on normal CT controls (`IQ-OTHNCCD`).
