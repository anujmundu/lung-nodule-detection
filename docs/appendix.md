# Appendix A: Architecture, Training Logs & Repository Structure

## A.1 Complete Architecture Listing: `yolov5s-casp.yaml`

*(Fused runtime summary: `151` layers, `11,882,168` parameters, `19.7 GFLOPs`; unfused training graph: `19.4M` params, `25.7 GFLOPs`.)*

```yaml
# YOLOv5s-CASP Configuration
nc: 1 # number of classes (nodule)
depth_multiple: 0.33 # model depth multiple
width_multiple: 0.50 # layer channel multiple
anchors:
  - [10,13, 16,30, 33,23] # P3/8
  - [30,61, 62,45, 59,119] # P4/16
  - [116,90, 156,198, 373,326] # P5/32

# Backbone
backbone:
  - [-1, 1, Conv, [64, 6, 2, 2]] # 0-P1/2
  - [-1, 1, Conv, [128, 3, 2]] # 1-P2/4
  - [-1, 3, C3, [128]] # 2
  - [-1, 1, CBAM, [128]] # 3: CBAM after first C3 stage
  - [-1, 1, Conv, [256, 3, 2]] # 4-P3/8
  - [-1, 6, C3, [256]] # 5
  - [-1, 1, CBAM, [256]] # 6: attention refinement stage
  - [-1, 1, Conv, [512, 3, 2]] # 7-P4/16
  - [-1, 9, C3, [512]] # 8
  - [-1, 1, CBAM, [512]] # 9: feature attention enhancement
  - [-1, 1, Conv, [1024, 3, 2]] # 10-P5/32
  - [-1, 3, CoT3, [1024, 1, False]] # 11: CoT3 instead of terminal C3 block
  - [-1, 1, ASPP, [1024, [1, 3, 5, 7]]] # 12: ASPP substituted for SPPF

# Head
head:
  - [-1, 1, Conv, [512, 1, 1]] # 13
  - [-1, 1, nn.Upsample, [None, 2, 'nearest']] # 14
  - [[-1, 9], 1, Concat, [1]] # 15: fuse with backbone P4 features
  - [-1, 3, C3, [512, False]] # 16
  - [-1, 1, CBAM, [512]] # 17: attention refinement in neck
  - [-1, 1, Conv, [256, 1, 1]] # 18
  - [-1, 1, nn.Upsample, [None, 2, 'nearest']] # 19
  - [[-1, 6], 1, Concat, [1]] # 20: fuse with backbone P3 features
  - [-1, 3, C3, [256, False]] # 21
  - [-1, 1, CBAM, [256]] # 22: attention enhancement in neck
  - [-1, 1, Conv, [256, 3, 2]] # 23
  - [[-1, 17], 1, Concat, [1]] # 24: merge with P4 head features
  - [-1, 3, C3, [512, False]] # 25
  - [-1, 1, CBAM, [512]] # 26: additional attention block
  - [-1, 1, Conv, [512, 3, 2]] # 27
  - [[-1, 12], 1, Concat, [1]] # 28: merge with P5 features
  - [-1, 3, CoT3, [1024, 1, False]] # 29: contextual transformer block
  - [[22, 26, 29], 1, Detect, [nc, anchors]] # 30: multi-scale detection head
```

---

## A.2 `CASP-LUNA16-640` Training Progression (`results.csv`)

Excerpt from [`yolov5/runs/train/casp_luna16_full_slices_run/results.csv`](../yolov5/runs/train/casp_luna16_full_slices_run/results.csv) (`985` train / `232` val slices at `640×640`, `batch=8`, `SGD lr0=0.1`):

```text
Epoch   Precision   Recall   mAP@0.5   mAP@0.5:0.95
 0/99     0.0000     0.0000   0.0000     0.0000
10/99     0.0018     0.6455   0.0056     0.0022
20/99     0.0660     0.2328   0.0435     0.0205
30/99     0.2119     0.2275   0.1785     0.0834
40/99     0.2180     0.3122   0.2061     0.0893
50/99     0.2877     0.3598   0.3015     0.1323
60/99     0.4546     0.3333   0.3547     0.1720
70/99     0.4254     0.4815   0.4302     0.2007
80/99     0.3764     0.4886   0.4330     0.2032
91/99     0.4851     0.5450   0.4761     0.2372   <-- best.pt fitness checkpoint
94/99     0.4623     0.5027   0.4797     0.2181   <-- peak val mAP@0.5
99/99     0.4857     0.4998   0.4772     0.2231

Held-out LUNA16 Test Split (216 images, 175 nodules, 42 background slices):
Scratch CASP (lr0=0.1):    P=0.523  R=0.503  mAP@0.5=0.515  mAP@0.5:0.95=0.268  (casp_luna16_full_slices_run)
Scratch CASP (lr0=0.01):   P=0.651  R=0.585  mAP@0.5=0.660  mAP@0.5:0.95=0.327  (casp_luna16_full_slices_lr001_run)
Scratch Baseline YOLOv5s:  P=0.704  R=0.691  mAP@0.5=0.703  mAP@0.5:0.95=0.358  (baseline_luna16_full_slices_run)
Baseline-X -> LUNA16-640:  P=0.771  R=0.703  mAP@0.5=0.764  mAP@0.5:0.95=0.359  (baseline_x_to_luna16_full_slices_run)
CASP-X -> LUNA16-640:      P=0.779  R=0.764  mAP@0.5=0.773  mAP@0.5:0.95=0.350  (casp_x_to_luna16_full_slices_run; val=0.774 / 0.393)
```

---

## A.3 Earlier X-Nodule Training Progression (`CASP-X`)

```text
Epoch   Precision   Recall   mAP@0.5   mAP@0.5:0.95
 0/99     0.125      0.264    0.100       0.024
20/99     0.623      0.587    0.611       0.311
40/99     0.734      0.672    0.727       0.401
60/99     0.768      0.696    0.772       0.439
80/99     0.785      0.706    0.798       0.460
99/99     0.792      0.708    0.809       0.467
```

---

## A.4 Failure Analysis Report Excerpt (`X-Nodule`)

```csv
Image,Failure Type,Best IoU,Ground Truth Count,Prediction Count,Description
00018003_002.jpg,False Negative,0.000,1,0,Very small nodule (3 px)
00019643_013.jpg,False Negative,0.000,1,0,Low contrast + small
00019682_000.jpg,False Negative,0.000,1,0,Subpleural + small
00004523_012.jpg,Misaligned,0.422,1,1,Irregular shape
00008008_021.jpg,Misaligned,0.384,1,1,Boundary location
00008897_002.jpg,Misaligned,0.449,1,1,Spiculated nodule
00010980_000.jpg,Misaligned,0.354,1,1,Boundary + subpleural
00012973_008.jpg,Misaligned,0.412,1,1,Boundary + rib overlap
00014274_008.jpg,Misaligned,0.391,1,1,Low contrast
```

---

## A.5 Complete Repository Structure

```text
Lung Nodule Detection/
├── yolov5/                                      # Custom YOLOv5 (CBAM, ASPP, CoT3)
│   ├── models/yolov5s-casp.yaml
│   ├── runs/train/casp_luna16_full_slices_run/  # CASP-LUNA16-640 best.pt & results.csv
│   └── runs/val/casp_luna16_full_slices_test/   # Held-out test curves & confusion matrix
├── data/
│   ├── raw/                                     # LUNA16 subset0–9 + annotations.csv
│   ├── luna16_full_slices/                      # Extracted 512x512 -600/1500 HU CT slices
│   ├── luna16_full_slices.yaml                  # Primary CT train/val/test YAML
│   ├── external_*.yaml                          # D:\data\ VinDr-CXR, Lung-PET-CT-Dx, IQ-OTHNCCD
│   ├── processed_patches/                       # Earlier 256x256 LUNA16 CT patches
│   ├── x_nodule/, nih_chestxray/, mri_detection_synthetic/
│   └── hyp.casp.yaml
├── src/
│   ├── prepare_luna16_slices.py                 # Full-slice CT extractor
│   ├── evaluate_external.py                     # Reproducible external benchmark runner
│   ├── save_casp_luna16_images.py               # CASP-LUNA16-640 visual generator
│   ├── preprocess.py, augment.py, evaluate.py, analyze_failures.py, utils.py
├── evaluation_results/
│   ├── casp_luna16_640/                         # CASP-LUNA16-640 figures, slices & curves
│   ├── external_validation_metrics.csv
│   ├── figure_external_validation_verified.png
│   └── EXTERNAL_VALIDATION_RESULTS.md
├── docs/                                        # Ordered chapters & dossiers (see docs/README.md)
├── LNCS/ & overleaf/                            # Conference manuscripts (RTX 3050 baseline series)
├── app.py, app_api.py, custom_modules.py, train_casp.py, requirements.txt
```
