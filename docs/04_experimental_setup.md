# Chapter 4: Experimental Setup

## 4.1 Shared Training Hyperparameters (`hyp.casp.yaml`)

All principal `YOLOv5-CASP` models share the unified SGD training schedule defined in [`data/hyp.casp.yaml`](../data/hyp.casp.yaml) and [`train_casp.py`](../train_casp.py):

| Parameter | Full-Slice CT (`2×2` & `lr0=0.01` Series) | CXR (`CASP-X` / `CASP-NIH`) | LUNA16 `256×256` Patches |
| :--- | :---: | :---: | :---: |
| **Model Config** | `yolov5s-casp.yaml` / `yolov5s.yaml` | `yolov5s-casp.yaml` | `yolov5s-casp.yaml` |
| **Initialization** | Scratch (`''`) & `X-Nodule` Transfer | Scratch (`CASP-X`) / Transfer (`CASP-NIH`) | Scratch (`weights=''`) |
| **Input Resolution** | `640×640` | `640×640` | `256×256` |
| **Epochs** | `100` | `100` | `300` |
| **Batch Size** | `8` | `8` | `16` |
| **Optimizer** | `SGD` | `SGD` | `SGD` |
| **Learning Rate (`lr0` / `lrf`)** | `0.1` (`hyp.casp.yaml`) & **`0.01` (`hyp.casp.lr001.yaml`)** | `0.1` / `0.01` | `0.1` / `0.01` |
| **Momentum / Weight Decay** | `0.937` / `0.0005` | `0.937` / `0.0005` | `0.937` / `0.0005` |
| **Loss Gains (`box` / `cls` / `obj`)** | `0.05` / `0.5` / `1.0` | `0.05` / `0.5` / `1.0` | `0.05` / `0.5` / `1.0` |

*(The synthetic MRI pipeline check ran for `50` epochs at `640×640`, `batch=4`.)*

---

## 4.2 Environment & Reproducibility Reference

- **Baseline Workstation Series (Manuscript `LNCS/main.tex` & `overleaf/main.tex`)**: Python `3.10`, PyTorch `2.5.1+cu121`, Torchvision `0.20.1+cu121`, CUDA `12.1`, YOLOv5 `v7.0`, NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM) and AMD Ryzen 7 6800H CPU (32 GB DDR5 RAM).
- **Local Verification & Full-Slice CT Environment (`.venv`)**: Python `3.10.11`, PyTorch `2.11.0+cu128`, `SimpleITK 2.6.0`, `opencv-python-headless`, deterministic `seed=0` (`opt.yaml`), and `YOLO_CONFIG_DIR` / `YOLOV5_CONFIG_DIR` isolated for offline execution.

---

## 4.3 Evaluation & Generalization Protocols

1. **In-Domain Held-Out Evaluation (`yolov5/val.py`)**:
   - Standard YOLO `mAP@0.5`, `mAP@0.5:0.95`, `Precision`, and `Recall` computed on held-out patient-disjoint splits (starting with `data/luna16_full_slices.yaml --task test --img 640`).
2. **Zero-Shot External Validation Protocol ([`src/evaluate_external.py`](../src/evaluate_external.py))**:
   - Unified operating thresholds across `D:\data\` cohorts: `imgsz=640`, `conf_thres=0.25`, `NMS IoU=0.45`, greedy localization `match IoU=0.50`.
   - Detection cohorts (`VinDr-CXR`, `Lung-PET-CT-Dx`) report Precision, Recall, F1, Mean Matched IoU, and `TP / FP / FN`.
   - Normal-control cohort (`IQ-OTHNCCD`, `416` empty-label normal CT slices) reports **Specificity** (`TN / (TN + FP)`) and **False Alarm Rate** (`FAR = 1 - Specificity`).
3. **Ablation Study Protocol (LUNA16 CT Patches)**:
   - Evaluates `Baseline YOLOv5s`, `+CBAM only`, `+ASPP only`, `+CoT3 only`, and `Full YOLOv5-CASP` (`yolov5s-casp.yaml`) under identical patch splits (`424 / 91 / 92`).
4. **Reference Throughput Protocol**:
   - Single-image latency/FPS benchmarked on `256×256` inputs for RTX 3050 GPU (`70.98 FPS` / `14.08 ms`) and AMD Ryzen 7 6800H CPU (`26.94 FPS` / `37.11 ms`).

---

## 4.4 Repository Organization

```text
Lung Nodule Detection/
├── yolov5/                        # Modified YOLOv5 (CBAM, ASPP, CoT3 in common.py / yolo.py)
│   ├── models/yolov5s-casp.yaml   # Architecture definition (151 layers fused, 11.88M params)
│   └── runs/train/casp_luna16_full_slices_run/  # CASP-LUNA16-640 weights/best.pt & results.csv
├── src/
│   ├── prepare_luna16_slices.py   # 512x512 -600/1500 HU full axial CT slice extractor
│   ├── evaluate_external.py       # Zero-shot evaluation on D:\data\ external cohorts
│   ├── save_casp_luna16_images.py # Detection composites, curves & CT comparison generator
│   ├── preprocess.py              # CLAHE & letterbox utilities
│   ├── augment.py                 # Albumentations training transforms
│   └── analyze_failures.py        # X-Nodule failure categorization
├── data/
│   ├── luna16_full_slices.yaml    # Primary full-slice CT split (985 / 232 / 216)
│   ├── external_*.yaml            # VinDr-CXR, Lung-PET-CT-Dx, IQ-OTHNCCD pointers
│   └── hyp.casp.yaml              # Shared SGD training hyperparameters
├── evaluation_results/
│   ├── casp_luna16_640/           # CASP-LUNA16-640 visuals, curves & CT comparison chart
│   ├── external_validation_metrics.csv
│   └── figure_external_validation_verified.png
├── LNCS/ & overleaf/              # Conference manuscripts (RTX 3050 series)
├── docs/                          # Systematic documentation (see docs/README.md)
├── app.py & app_api.py            # Streamlit CADx workstation & FastAPI REST backend
└── train_casp.py                  # Unified training launcher
```
