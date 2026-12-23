# Chapter 8: Conclusion and Future Work

## 8.1 Overall Conclusion

This project designed, trained, and validated **YOLOv5-CASP** (`CBAM + ASPP + CoT3`) across thoracic CT and chest radiography, culminating in the **`CASP-LUNA16-640` full-slice CT pipeline** and zero-shot multi-cohort external benchmarking:

1. **Full-Slice HU-Windowed CT + `2×2` Transfer Validation (`CASP-X → LUNA16-640`)**:
   - Re-extracting `512×512` `-600/1500 HU` whole axial slices from LUNA16 (patient-disjoint `985 / 232 / 216` splits) solved the `0 TP` external transfer collapse of `256×256` CT patches.
   - Stabilizing SGD to `lr0=0.01` eliminated `NaN` losses and boosted scratch `CASP` (`0.515 → 0.660` test `mAP@0.5`; `103 → 126 TP`).
   - Under fair `X-Nodule` transfer initialization (`lr0=0.01`), **`CASP-X → LUNA16-640`** achieved **`0.773 mAP@0.5`** on held-out test (`0.774` val / `0.393` @0.5:0.95), **`214 TP`** (`0.3646` P, `0.1763` R, `0.2376` F1) on `Lung-PET-CT-Dx`, and **`86.78%` specificity** (`55 FP`) on `IQ-OTHNCCD`—outperforming paired **`Baseline-X → LUNA16-640`** (`0.764` test, `0.712` val, `202 TP`, `84.13%` specificity).
2. **External Multi-Modal Generalization (`CASP-X` & `CASP-NIH`)**:
   - `CASP-NIH` nearly doubled `VinDr-CXR` precision (`0.3037` vs. `0.1624` Baseline YOLOv5s) and achieved **`92.07%` specificity** on `IQ-OTHNCCD` Normal CT controls (vs. `38.46%` Baseline).
   - `CASP-X` doubled zero-shot `Lung-PET-CT-Dx` recall (`0.3270` vs. `0.1631` Baseline), trading off normal-CT specificity (`37.50%`).
3. **In-Domain Foundations & Real-Time Deployment**:
   - `CBAM + ASPP + CoT3` improved LUNA16 CT patch detection by `+78.5%` relative (`0.382` vs. `0.214`), `CASP-X` achieved `0.809 mAP@0.5` on `X-Nodule` (`738 TP / 6 FN / 11 MIS / 0 FP`), `CASP-NIH` reached `0.644 mAP@0.5`, and `YOLOv5-CASP` ran at `70.98 FPS` (`256×256`) on an RTX 3050 GPU inside the interactive PACS workstation ([`app.py`](../app.py)).

---

## 8.2 Future Work Roadmap

1. **Transfer-Initialized `CASP-LUNA16-640`**: Fine-tune `CASP-LUNA16-640` starting from `CASP-NIH` or `CASP-X` weights (instead of `weights=''`) and tune confidence operating points (`0.15–0.25`) to raise `Lung-PET-CT-Dx` recall while retaining high normal-CT specificity.
2. **Higher Input Resolution (`1024×1024`) & `P2/4` Head**: Use gradient checkpointing to detect sub-5px peripheral nodules missed at `640×640`.
3. **Lung-Field Masking & Oriented Bounding Boxes (OBB)**: Reduce subpleural boundary misalignments and better fit irregular/spiculated lesions.
4. **3-D Volumetric Multi-Slice Context & Clinical Reader Study**: Incorporate adjacent CT slice context (`2.5D/3D`) and conduct a prospective radiologist reader study on real clinical PACS cohorts.
