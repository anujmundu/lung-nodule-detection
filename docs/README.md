# Documentation Index (`docs/`)

This folder is organized in a strict, sequential reading order so that **the primary full-slice CT experiment (`CASP-LUNA16-640`) appears first**, followed by cross-cohort external validation, earlier in-domain/patch baselines, system architecture, and manuscript records.

> **Quick Orientation (Avoid Mixing Checkpoints):**
> - **`CASP-LUNA16-640` Full-Slice CT Series *(Primary CT Update — Placed First Everywhere)***: Trained for 100 epochs at `640×640` on `512×512` `-600/1500 HU` full axial CT slices (`luna16_full_slices`, patient-disjoint `985 / 232 / 216` slices). Stabilizing `lr0=0.01` lifts scratch `CASP` from `0.515` (`lr0=0.1`) to **`0.660 mAP@0.5`**, and fair `X-Nodule` transfer (**`CASP-X → LUNA16-640`**) reaches **`0.773 mAP@0.5`** on held-out LUNA16 test (`0.774` val), **`214 TP` (`0.2376` F1)** on zero-shot `Lung-PET-CT-Dx`, and **`86.78%` specificity** on `IQ-OTHNCCD` Normal CT controls—outperforming paired `Baseline-X → LUNA16-640` (`0.764` test, `0.712` val, `202 TP`, `84.13%` specificity).
> - **`CASP-X` (`X-Nodule`) & `CASP-NIH` (`NIH ChestX-ray14`)**: `640×640` chest radiograph checkpoints evaluated in-domain (`0.809` and `0.644` mAP@0.5) and zero-shot across `VinDr-CXR`, `Lung-PET-CT-Dx`, and `IQ-OTHNCCD`.
> - **`CASP-LUNA16 (Patches)`**: Earlier `256×256` cropped-ROI LUNA16 ablation model (`0.382 mAP@0.5` in-domain vs. `0.214` Baseline YOLOv5s); superseded for full-slice CT transfer because zoomed patches yielded `0 TP` on uncropped `Lung-PET-CT-Dx` scans.

---

## Systematic Reading Order

| Order | Document | Scope & What It Covers |
| :---: | :--- | :--- |
| **0** | [`master.md`](master.md) | **Master Project Dossier** — Starts with `CASP-LUNA16-640` full-slice CT results, followed by multi-cohort external validation, earlier in-domain baselines, algorithmic math, and workstation architecture. |
| **1** | [`01_introduction.md`](01_introduction.md) | Clinical motivation, small-nodule detection bottlenecks, and ordered research contributions (CT full-slice, CXR, external validation, and ablations). |
| **2** | [`02_literature_review.md`](02_literature_review.md) | Classical CAD, CNN/YOLO detectors, CBAM/ASPP/CoT3 foundations, and verified 2023–2026 medical nodule detection studies (`Ji et al. 2023`, `NODE21 2024`, `YOLOv8-BCD 2025`, `HARM-YOLO 2026`). |
| **3** | [`03_materials_and_methods.md`](03_materials_and_methods.md) | Datasets ordered with **LUNA16 Full Axial Slices (`512×512`, `-600/1500 HU`) first**, then LUNA16 patches, X-Nodule, NIH CXR14, synthetic MRI check, external cohorts (`D:\data\`), and YOLOv5-CASP modules. |
| **4** | [`04_experimental_setup.md`](04_experimental_setup.md) | Unified training hyperparameters (`640×640`, `batch=8`, `SGD`, `lr0=0.1`, `100` epochs), evaluation rules, hardware/software reference, and repository map. |
| **5** | [`05_results_and_ablation.md`](05_results_and_ablation.md) | Quantitative results ordered strictly: **5.2 `CASP-LUNA16-640` Full-Slice CT** → **5.3 External Generalization** → **5.4 LUNA16 Patch Ablation** → **5.5 CXR (`X-Nodule` / `NIH`)** → **5.6 Benchmarks, MRI Check & Speed**. |
| **6** | [`06_failure_case_analysis.md`](06_failure_case_analysis.md) | Failure breakdown across `CASP-LUNA16-640` external CT errors (`Lung-PET-CT-Dx` misses / `IQ-OTHNCCD` FPs) and exhaustive `X-Nodule` test categorization (`738 TP / 6 FN / 11 MIS / 0 FP`). |
| **7** | [`07_discussion.md`](07_discussion.md) | Interpretation of why full-slice HU-windowed training fixed CT transfer, Recall vs. Specificity trade-offs, SOTA comparison, and clinical/dataset caveats. |
| **8** | [`08_conclusion_and_future_work.md`](08_conclusion_and_future_work.md) | Overall project conclusion and prioritized next steps (CT transfer initialization, `1024×1024` P2 head, lung masking, OBB, reader study). |
| **A** | [`appendix.md`](appendix.md) | `yolov5s-casp.yaml` layer specification, `CASP-LUNA16-640` and `X-Nodule` training logs, failure CSV excerpt, and complete file directory tree. |
| **B** | [`system_workflow_and_architecture.md`](system_workflow_and_architecture.md) | Clinical workstation (`app.py`), FastAPI REST bridge (`app_api.py`), and end-to-end Mermaid workflow diagrams. |
| **C** | [`response_to_reviewers.md`](response_to_reviewers.md) | Synchronized record of Reviewer #2 revisions applied to [LNCS/main.tex](../LNCS/main.tex) and [overleaf/main.tex](../overleaf/main.tex). |

---

## Key Result Artifacts Outside `docs/`
- **Primary `CASP-LUNA16-640` Visuals & Curves**: [`evaluation_results/casp_luna16_640/`](../evaluation_results/casp_luna16_640/)
- **Primary `CASP-LUNA16-640` Weights & Log**: [`yolov5/runs/train/casp_luna16_full_slices_run/weights/best.pt`](../yolov5/runs/train/casp_luna16_full_slices_run/weights/best.pt) & [`results.csv`](../yolov5/runs/train/casp_luna16_full_slices_run/results.csv)
- **External Benchmark CSV & Figure**: [`evaluation_results/external_validation_metrics.csv`](../evaluation_results/external_validation_metrics.csv) & [`figure_external_validation_verified.png`](../evaluation_results/figure_external_validation_verified.png)
- **Paper Manuscripts (RTX 3050 Baseline Series)**: [`LNCS/main.tex`](../LNCS/main.tex) & [`overleaf/main.tex`](../overleaf/main.tex)
