================================================================================
YOLOv5-CASP: MASTER EVALUATION & PERFORMANCE SUMMARY
================================================================================

1. PRIMARY FULL-SLICE CT BENCHMARK (512x512 -600/1500 HU -> 640x640, 2x2 + lr0=0.01 Series):
---------------------------------------------------------------------------------------
  CASP-X -> LUNA16-640 (Best Transfer CT, lr0=0.01):
    Held-Out Test:   mAP@0.5=0.773, mAP@0.5:0.95=0.350, P=0.779, R=0.764
    Validation:      mAP@0.5=0.774, mAP@0.5:0.95=0.393, P=0.791, R=0.693
    Lung-PET-CT-Dx:  214 TP / 373 FP / 1,000 FN (P=0.3646, R=0.1763, F1=0.2376, Mean IoU=0.6828)
    IQ-OTHNCCD:      Specificity=0.8678 (86.78%), FAR=0.1322 (55 FP)
  Baseline-X -> LUNA16-640 (Paired Transfer Control, lr0=0.01):
    Held-Out Test:   mAP@0.5=0.764, mAP@0.5:0.95=0.359, P=0.771, R=0.703
    Validation:      mAP@0.5=0.712, mAP@0.5:0.95=0.372, P=0.749, R=0.672
    Lung-PET-CT-Dx:  202 TP / 316 FP / 1,012 FN (P=0.3900, R=0.1664, F1=0.2333, Mean IoU=0.6825)
    IQ-OTHNCCD:      Specificity=0.8413 (84.13%), FAR=0.1587 (66 FP)
  CASP-LUNA16-640 (Scratch, stabilized lr0=0.01):
    Held-Out Test:   mAP@0.5=0.660, mAP@0.5:0.95=0.327, P=0.651, R=0.585
    Validation:      mAP@0.5=0.586, mAP@0.5:0.95=0.292, P=0.661, R=0.508
    Lung-PET-CT-Dx:  126 TP / 489 FP / 1,088 FN (P=0.2049, R=0.1038, F1=0.1378, Mean IoU=0.6919)
    IQ-OTHNCCD:      Specificity=0.8101 (81.01%), FAR=0.1899 (79 FP)
  CASP-LUNA16-640 (Initial Scratch, lr0=0.1):
    Held-Out Test:   mAP@0.5=0.515, mAP@0.5:0.95=0.268, P=0.523, R=0.503
    Validation:      mAP@0.5=0.475, mAP@0.5:0.95=0.236, P=0.484, R=0.545
    Lung-PET-CT-Dx:  103 TP / 460 FP / 1,111 FN (P=0.1829, R=0.0848, F1=0.1159, Mean IoU=0.6887)
    IQ-OTHNCCD:      Specificity=0.8678 (86.78%), FAR=0.1322 (55 FP)
  Baseline YOLOv5s (Scratch, lr0=0.1):
    Held-Out Test:   mAP@0.5=0.703, mAP@0.5:0.95=0.358, P=0.704, R=0.691
    Validation:      mAP@0.5=0.677, mAP@0.5:0.95=0.349, P=0.672, R=0.624
    Lung-PET-CT-Dx:  146 TP / 363 FP / 1,068 FN (P=0.2868, R=0.1203, F1=0.1695, Mean IoU=0.6885)
    IQ-OTHNCCD:      Specificity=0.9014 (90.14%), FAR=0.0986 (41 FP)
  Visuals & Curves:  evaluation_results/casp_luna16_640/

2. ZERO-SHOT EXTERNAL COHORT BENCHMARK (640x640, CASP-X / CASP-NIH / Baseline YOLOv5s):
---------------------------------------------------------------------------------------
  VinDr-CXR (1,026 CXRs, 2,578 boxes):
    CASP-NIH:        Precision=0.3037 (+87.0% rel. vs Baseline 0.1624), Mean IoU=0.6646, FP=188
    CASP-X:          Precision=0.1628, Recall=0.0760, F1=0.1036, Mean IoU=0.6426, FP=1,008
    Baseline YOLOv5s: Precision=0.1624, Recall=0.0931, F1=0.1183, Mean IoU=0.6316, FP=1,238
  Lung-PET-CT-Dx (1,200 CT slices, 1,214 boxes):
    CASP-X:          Recall=0.3270 (397 TP, F1=0.2540, Mean IoU=0.6947 vs Baseline 0.1631 / 198 TP)
    CASP-NIH:        Precision=0.2229, Recall=0.0321, F1=0.0562, Mean IoU=0.6947 (39 TP)
    Baseline YOLOv5s: Precision=0.1692, Recall=0.1631, F1=0.1661, Mean IoU=0.6499 (198 TP)
  IQ-OTHNCCD Normal Controls (416 empty-label CT slices):
    CASP-NIH:        Specificity=0.9207 (92.07%), FAR=0.0793 (33 FP)
    Baseline YOLOv5s: Specificity=0.3846 (38.46%), FAR=0.6154 (256 FP)
    CASP-X:          Specificity=0.3750 (37.50%), FAR=0.6250 (260 FP)

3. IN-DOMAIN CHEST X-RAY BENCHMARKS (640x640, RTX 3050 Series):
---------------------------------------------------------------------------------------
  X-Nodule (201 positive test radiographs, 755 nodules):
    CASP-X:          mAP@0.5=0.809, mAP@0.5:0.95=0.467, P=0.792, R=0.708, F1=0.748 (738 TP / 6 FN / 11 MIS / 0 FP)
    Baseline YOLOv5s: mAP@0.5=0.777, P=0.722, R=0.732, F1=0.727 (0.799 peak val)
    YOLOv8s:         mAP@0.5=0.807, P=0.752, R=0.739, F1=0.745
    Inference Speed: 70.98 FPS (14.08 ms) on RTX 3050 GPU (256x256); 26.94 FPS (37.11 ms) on CPU
  NIH ChestX-ray 14 (100-Epoch Transfer from CASP-X):
    CASP-NIH:        mAP@0.5=0.644, mAP@0.5:0.95=0.431, P=0.627, R=0.677, F1=0.651

4. EARLIER LUNA16 CT PATCHES BENCHMARK (256x256 ROI Crops):
---------------------------------------------------------------------------------------
  YOLOv5-CASP:       mAP@0.5=0.382 (+78.5% rel. vs Baseline 0.214), P=0.492, R=0.527, F1=0.509
  Baseline YOLOv5s:  mAP@0.5=0.214, P=0.289, R=0.385, F1=0.330
  Note:              Emitted 0 TP on full-slice Lung-PET-CT-Dx; superseded by CASP-LUNA16-640.

5. SYNTHETIC MRI PIPELINE CHECK (NON-CLINICAL):
---------------------------------------------------------------------------------------
  Synthetic MRI:     56 images (40 train / 16 val, centered generated boxes): mAP@0.5=0.615, P=0.575, R=0.750, F1=0.652
================================================================================
