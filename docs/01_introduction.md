# Chapter 1: Introduction

## 1.1 Why This Research Matters

Lung cancer remains a leading cause of global cancer mortality (GLOBOCAN 2022 estimates ~1.8 million deaths annually). Early-stage detection substantially improves five-year survival, yet pulmonary nodules are frequently subtle ($3\text{--}10\text{ mm}$), low contrast, and visually obscured by ribs, clavicles, or pulmonary vasculature.

- **Thoracic Computed Tomography (CT)**: Provides high-resolution cross-sectional parenchymal detail without bone superposition (e.g., LUNA16 and Lung-PET-CT-Dx), creating a heavy slice-by-slice review workload for radiologists.
- **Chest Radiographs (CXR)**: Inexpensive and widely accessible for frontline screening (e.g., X-Nodule, NIH ChestX-ray14, VinDr-CXR), but suffers from overlapping anatomy and high false-positive rates in conventional detectors.
- **Magnetic Resonance Imaging (MRI)**: Radiation-free, though lacking large public bounding-box nodule benchmarks; in this project it is restricted strictly to a non-clinical pipeline execution check.

### Aim of This Research
Develop and validate **YOLOv5-CASP**, a compact one-stage detector integrating **CBAM**, **ASPP**, and **CoT3** modules, and evaluate both **full-slice thoracic CT detection (`CASP-LUNA16-640`)** and **cross-modality chest X-ray / zero-shot multi-cohort generalization**.

---

## 1.2 Core Detection Challenges

1. **Small Target Scale**: Early nodules span only a few pixels and risk vanishing across repeated spatial downsampling stages.
2. **Anatomical Clutter & Mimics**: Vessel bifurcations (on CT) and rib/clavicle crossings (on CXR) mimic nodular opacities and elevate false alarms.
3. **Domain & Scale Shift Across Datasets**: Detectors trained on zoomed CT ROI crops (`256×256`) fail to transfer to uncropped hospital CT slices unless trained on full-slice HU-windowed anatomy (`CASP-LUNA16-640`).
4. **Specificity on Healthy Controls**: High sensitivity must not cause excessive alert fatigue on normal negative-control scans.
5. **Real-Time Clinical Throughput**: Screening workflows require low-latency inference on accessible workstation hardware.

---

## 1.3 Ordered Objectives & Scope

1. **Primary CT Full-Slice Study (`CASP-LUNA16-640`)**: Extract patient-disjoint `512×512` `-600/1500 HU` axial CT slices from LUNA16, train `YOLOv5-CASP` at `640×640` for `100` epochs, and verify held-out CT accuracy plus zero-shot transfer to `Lung-PET-CT-Dx` and `IQ-OTHNCCD`.
2. **Zero-Shot Multi-Cohort External Validation**: Benchmark `CASP-LUNA16-640`, `CASP-X`, `CASP-NIH`, and `Baseline YOLOv5s` across unseen cohorts (`VinDr-CXR`, `Lung-PET-CT-Dx`, and `IQ-OTHNCCD` Normal Controls).
3. **In-Domain Baselines & Component Ablations**: Isolate CBAM, ASPP, and CoT3 contributions on LUNA16 `256×256` CT patches (`0.382` vs. `0.214 mAP@0.5`), benchmark `X-Nodule` (`0.809` vs. `0.777` retrained Baseline YOLOv5s) and `NIH ChestX-ray14` transfer (`0.644 mAP@0.5`), and verify pipeline execution on synthetic MRI (`0.615 mAP@0.5`).
4. **Failure Case Categorization & Workstation Integration**: Quantify missed nodules, misalignments, and normal-control false alarms, and deploy the detector in a Streamlit + FastAPI PACS CADx workstation.

---

## 1.4 Summary of Verified Contributions

- **Full-Slice CT Generalization (`CASP-LUNA16-640` Series)**: Under stabilized `lr0=0.01` and `X-Nodule` transfer initialization, **`CASP-X → LUNA16-640`** reached **`0.773 mAP@0.5`** on held-out LUNA16 axial slices (`0.774` val / `0.393` @0.5:0.95), **`214` zero-shot detections** (`0.3646` P, `0.2376` F1) on `Lung-PET-CT-Dx`, and **`86.78%` specificity** on `IQ-OTHNCCD` Normal CT controls—outperforming paired `Baseline-X → LUNA16-640` (`0.764` test, `0.712` val, `202 TP`, `84.13%` specificity), scratch `CASP` (`0.515` at `lr0=0.1` / `0.660` at `lr0=0.01`), and the earlier `256×256` patch checkpoint (`0 TP` externally).
- **External Cross-Cohort Gains (`CASP-X` & `CASP-NIH`)**: `CASP-NIH` raised `VinDr-CXR` precision from `0.1624` to **`0.3037`** (+87.0% relative) and reached **`92.07%` specificity** on `IQ-OTHNCCD` Normal CT controls (vs. `38.46%` Baseline), while `CASP-X` doubled zero-shot `Lung-PET-CT-Dx` recall from `0.1631` to **`0.3270`**.
- **In-Domain & Ablation Results**: Full `CBAM + ASPP + CoT3` synergy boosted LUNA16 CT patch detection by `+78.5%` relative (`0.382` vs. `0.214`), while `CASP-X` reached `0.809 mAP@0.5` on the 201-image positive `X-Nodule` test split (`738 TP / 6 FN / 11 MIS / 0 FP`).
- **Real-Time Efficiency**: Benchmarked at **`70.98 FPS` (`14.08 ms`)** on an NVIDIA RTX 3050 Laptop GPU (`256×256`) and **`26.94 FPS`** on CPU.

---

## 1.5 Organization of Documentation

- **Chapter 2**: Literature Review (classical CAD to verified 2023–2026 medical detectors)
- **Chapter 3**: Materials, Datasets (ordered starting with LUNA16 full axial slices), and YOLOv5-CASP Architecture
- **Chapter 4**: Experimental Setup & Shared Training Protocols
- **Chapter 5**: Experimental Results (`CASP-LUNA16-640` first, then external validation, patch ablations, and CXR)
- **Chapter 6**: Failure Case Analysis (CT and CXR)
- **Chapter 7**: Discussion, Limitations & Clinical Trade-offs
- **Chapter 8**: Conclusion & Future Work
