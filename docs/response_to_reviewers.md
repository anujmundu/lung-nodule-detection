# Response to Reviewers (Paper ID 716)

**Paper ID**: 716  
**Paper Title**: *Lung Nodule Detection in Chest X-Ray and CT Images Using an Enhanced YOLOv5-CASP Framework*  
**Manuscript Files**: [`../LNCS/main.tex`](../LNCS/main.tex) (Springer LNCS) & [`../overleaf/main.tex`](../overleaf/main.tex) (IEEE)  

---

We thank Reviewer #2 for the constructive feedback and overall acceptance recommendation, and for highlighting specific weaknesses regarding the single-source X-Nodule test behavior, synthetic MRI scoping, recent 2024–2026 literature, template formatting, and float/reference consistency.

*(Note: Both conference manuscripts currently retain only the genuine RTX 3050 experimental series. The subsequent `CASP-LUNA16-640` full-slice CT experiment documented first in `docs/` serves as a follow-up technical extension and is archived separately in [`evaluation_results/casp_luna16_640/`](../evaluation_results/casp_luna16_640/).)*

---

## Point-by-Point Summary of Manuscript Revisions Applied

| Reviewer #2 Feedback | Action Taken in [`LNCS/main.tex`](../LNCS/main.tex) & [`overleaf/main.tex`](../overleaf/main.tex) |
| :--- | :--- |
| **Unusually high X-Nodule (`0.809 mAP@0.5` / `0 FP`)** | Explicitly disclosed in Methodology, Results, and Discussion that all `201` X-Nodule test radiographs are positive (`755` nodules, zero healthy negative controls) from a single dataset source, so `0.809 / 0 FP` reflects in-domain performance rather than broad clinical specificity. |
| **Cross-cohort clinical generalization** | Added verified `640×640` zero-shot external validation across **VinDr-CXR** (`n=1,026`: `CASP-NIH` precision `0.3037` vs. `0.1624` Baseline), **Lung-PET-CT-Dx** (`n=1,200`: `CASP-X` recall `0.3270` vs. `0.1631` Baseline), and **IQ-OTHNCCD Normal Controls** (`n=416`: `CASP-NIH` `92.07%` specificity vs. `38.46%` Baseline). |
| **Codebase consistency & baseline verification** | Corrected initial SGD learning rate (`0.01 → 0.1`), fixed the duplicated `0.214` X-Nodule Baseline YOLOv5s metric to the verified retrained X-Nodule baseline (`0.777 mAP@0.5`, `0.722` precision, `0.732` recall, `0.727` F1), and explicitly noted why `256×256` patch-trained `CASP-LUNA16` was excluded from full-slice Table 3 (`0 TP` on `Lung-PET-CT-Dx`). |
| **Synthetic MRI annotations caveat** | Scoped the `56`-image synthetic MRI experiment (`40` train / `16` val, generated centered boxes) explicitly as a **non-clinical pipeline-execution check** rather than clinical MRI validation. |
| **1. Update Literature Review (2024–2026)** | Added verified citations in [`LNCS/references.bib`](../LNCS/references.bib): Ji et al. (2023), NODE21 (Sogancioglu et al., 2024), YOLOv8-BCD (Zhu et al., 2025), and HARM-YOLO (Li et al., 2026). |
| **2. Refer to all Figures & Tables** | Ensured every table (`tab:data`, `tab:mainresults`, `tab:external`) and figure (`fig:architecture` through `fig:external`) is explicitly cited in text. |
| **3. English Consistency** | Standardized terminology (`Chest X-ray`, `NIH ChestX-ray14`, `mAP@0.5`) and removed repetitive phrasing. |
| **4. Conference Template Formatting** | Tightened LNCS float placements (`[t]` / `[htbp]`) and adjusted `\tabcolsep` for clean table alignment. |
| **5. Uniform References (`splncs04`)** | Protected capitalization with `{...}`, removed inconsistent `et al.` entries, and added complete journal volumes, pages, and DOIs. |
