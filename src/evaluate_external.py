"""
Reproducible External Multi-Modal Validation Script for YOLOv5-CASP.
Evaluates trained checkpoints against external cohorts defined in data/external_*.yaml:
  - VinDr-CXR (Chest Radiography detection: precision, recall, F1, mean IoU, FPS)
  - Lung-PET-CT-Dx (Thoracic CT zero-shot detection: recall, precision, F1, mean IoU, FPS)
  - IQ-OTHNCCD (Thoracic CT healthy-control specificity & false-alarm rate on normal slices)
"""

import argparse
import csv
import pathlib
import platform
import sys
import time
from pathlib import Path

if platform.system() != "Windows":
    pathlib.WindowsPath = pathlib.PosixPath

import cv2
import numpy as np
import torch
import yaml

WORKSPACE_DIR = Path(__file__).parent.parent.resolve()
YOLOV5_DIR = WORKSPACE_DIR / "yolov5"
for p in (str(WORKSPACE_DIR), str(YOLOV5_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from models.experimental import attempt_load
from src.utils import compute_iou
from utils.augmentations import letterbox
from utils.general import check_img_size, non_max_suppression, scale_boxes

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

COHORT_SPECS = {
    "vindr_cxr": {
        "name": "VinDr-CXR",
        "modality": "Chest Radiography (CXR)",
        "yaml": WORKSPACE_DIR / "data" / "external_vindr_cxr.yaml",
        "casp_weights": WORKSPACE_DIR / "Detection Results" / "1_YOLOv5_CASP_X_Nodule_SOTA" / "weights" / "best.pt",
        "default_imgsz": 640,
        "eval_mode": "detection",
    },
    "lung_pet_ct": {
        "name": "Lung-PET-CT-Dx",
        "modality": "Thoracic CT (Detection)",
        "yaml": WORKSPACE_DIR / "data" / "external_lung_pet_ct.yaml",
        "casp_weights": WORKSPACE_DIR / "Detection Results" / "1_YOLOv5_CASP_X_Nodule_SOTA" / "weights" / "best.pt",
        "default_imgsz": 640,
        "eval_mode": "detection",
    },
    "iq_othnccd": {
        "name": "IQ-OTHNCCD (Normal Controls)",
        "modality": "Thoracic CT (Normal Controls)",
        "yaml": WORKSPACE_DIR / "data" / "external_iq_othnccd.yaml",
        "casp_weights": WORKSPACE_DIR / "Detection Results" / "1_YOLOv5_CASP_X_Nodule_SOTA" / "weights" / "best.pt",
        "default_imgsz": 640,
        "eval_mode": "specificity",
    },
}

NIH_CASP_WEIGHTS = WORKSPACE_DIR / "Detection Results" / "2_YOLOv5_CASP_NIH_ChestXray_100Ep_SOTA" / "weights" / "best.pt"
BASELINE_WEIGHTS = WORKSPACE_DIR / "Detection Results" / "4_Ablation_Baseline_YOLOv5s" / "weights" / "best.pt"


def load_yaml_dataset_paths(yaml_path: Path):
    """Resolves image and label validation directories from a YOLO dataset YAML file."""
    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    base = Path(cfg["path"])
    if not base.is_absolute():
        base = (WORKSPACE_DIR / base).resolve()

    val_rel = cfg.get("val", "images/val")
    img_dir = (base / val_rel).resolve()
    lbl_dir = Path(str(img_dir).replace(f"{pathlib.os.sep}images{pathlib.os.sep}", f"{pathlib.os.sep}labels{pathlib.os.sep}"))
    if lbl_dir == img_dir:
        lbl_dir = base / "labels" / "val"
    return img_dir, lbl_dir


def load_yolo_gt_boxes(label_path: Path, img_w: int, img_h: int):
    """Reads YOLO normalized labels into pixel [x1, y1, x2, y2] bounding boxes."""
    if not label_path.exists():
        return []
    boxes = []
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            _, cx, cy, bw, bh = map(float, parts[:5])
            x1 = (cx - bw / 2.0) * img_w
            y1 = (cy - bh / 2.0) * img_h
            x2 = (cx + bw / 2.0) * img_w
            y2 = (cy + bh / 2.0) * img_h
            boxes.append([x1, y1, x2, y2])
    return boxes


def match_predictions_greedy(gt_boxes, pred_boxes, iou_thres=0.5):
    """Matches confidence-sorted predictions greedily against GT boxes."""
    if not gt_boxes or not pred_boxes:
        return [], len(gt_boxes), len(pred_boxes)

    matched_gt = set()
    matched_ious = []
    fp = 0
    for pred in pred_boxes:
        best_iou = 0.0
        best_idx = -1
        for idx, gt in enumerate(gt_boxes):
            if idx in matched_gt:
                continue
            iou = compute_iou(gt, pred[:4])
            if iou > best_iou:
                best_iou = iou
                best_idx = idx
        if best_idx >= 0 and best_iou >= iou_thres:
            matched_gt.add(best_idx)
            matched_ious.append(best_iou)
        else:
            fp += 1
    fn = len(gt_boxes) - len(matched_gt)
    return matched_ious, fn, fp


def run_single_image(model, img0, imgsz, stride, device, conf_thres, iou_thres):
    """Runs letterbox preprocessing, model forward pass, and NMS on one BGR image."""
    img = letterbox(img0, imgsz, stride=stride, auto=True)[0]
    img = img.transpose((2, 0, 1))[::-1]
    img = np.ascontiguousarray(img)
    tensor = torch.from_numpy(img).to(device).float() / 255.0
    if tensor.ndim == 3:
        tensor = tensor[None]

    t0 = time.perf_counter()
    with torch.no_grad():
        pred = model(tensor)[0]
        det = non_max_suppression(pred, conf_thres=conf_thres, iou_thres=iou_thres, max_det=300)[0]
    elapsed = time.perf_counter() - t0

    preds = []
    if len(det):
        det[:, :4] = scale_boxes(tensor.shape[2:], det[:, :4], img0.shape).round()
        for *xyxy, conf, _ in det:
            preds.append([float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3]), float(conf)])
        preds.sort(key=lambda b: b[4], reverse=True)
    return preds, elapsed


def evaluate_cohort(
    cohort_key: str,
    weights_path: Path,
    model_label: str,
    conf_thres: float = 0.25,
    iou_thres: float = 0.45,
    match_iou: float = 0.50,
    imgsz_override: int = 0,
    max_images: int = 0,
):
    """Evaluates a checkpoint on one external cohort and returns a summary metrics dict."""
    spec = COHORT_SPECS[cohort_key]
    img_dir, lbl_dir = load_yaml_dataset_paths(spec["yaml"])
    if not img_dir.exists():
        raise FileNotFoundError(f"External dataset directory not found: {img_dir}")
    if not weights_path.exists():
        raise FileNotFoundError(f"Model weights not found: {weights_path}")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = attempt_load(str(weights_path), device=device)
    model.eval()
    stride = int(model.stride.max())
    imgsz = check_img_size(imgsz_override or spec["default_imgsz"], s=stride)

    image_paths = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if spec["eval_mode"] == "specificity":
        # IQ-OTHNCCD positive slices use placeholder 0.5/0.5/0.3/0.3 boxes; evaluate specificity on empty Normal controls.
        image_paths = [p for p in image_paths if not load_yolo_gt_boxes(lbl_dir / f"{p.stem}.txt", 1, 1)]
    if max_images > 0:
        image_paths = image_paths[:max_images]

    total_time = 0.0
    tp_total = 0
    fp_total = 0
    fn_total = 0
    ious_all = []
    tn_images = 0
    fp_images = 0

    evaluated = 0
    for img_path in image_paths:
        img0 = cv2.imread(str(img_path))
        if img0 is None:
            raise RuntimeError(f"Failed to read image (check file permissions/path): {img_path}")
        evaluated += 1
        h0, w0 = img0.shape[:2]
        gt_boxes = load_yolo_gt_boxes(lbl_dir / f"{img_path.stem}.txt", w0, h0)
        preds, dt = run_single_image(model, img0, imgsz, stride, device, conf_thres, iou_thres)
        total_time += dt

        if spec["eval_mode"] == "specificity":
            if len(preds) == 0:
                tn_images += 1
            else:
                fp_images += 1
        else:
            matched_ious, fn, fp = match_predictions_greedy(gt_boxes, preds, iou_thres=match_iou)
            tp_total += len(matched_ious)
            fn_total += fn
            fp_total += fp
            ious_all.extend(matched_ious)

    if evaluated == 0:
        raise RuntimeError(f"No images evaluated in {img_dir}")
    fps = round(evaluated / total_time, 2) if total_time > 0 else 0.0

    result = {
        "Cohort": spec["name"],
        "Modality": spec["modality"],
        "Model": model_label,
        "Images": evaluated,
        "ImgSz": imgsz,
        "FPS": fps,
        "Precision": "-",
        "Recall": "-",
        "F1": "-",
        "MeanMatchedIoU": "-",
        "Specificity": "-",
        "FalseAlarmRate": "-",
        "TP": tp_total,
        "FP": fp_total,
        "FN": fn_total,
    }

    if spec["eval_mode"] == "specificity":
        total_norm = tn_images + fp_images
        spec_val = tn_images / total_norm if total_norm else 0.0
        far_val = fp_images / total_norm if total_norm else 0.0
        result["Specificity"] = round(spec_val, 4)
        result["FalseAlarmRate"] = round(far_val, 4)
        result["FP"] = fp_images
    else:
        prec = tp_total / (tp_total + fp_total) if (tp_total + fp_total) else 0.0
        rec = tp_total / (tp_total + fn_total) if (tp_total + fn_total) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        mean_iou = float(np.mean(ious_all)) if ious_all else 0.0
        result["Precision"] = round(prec, 4)
        result["Recall"] = round(rec, 4)
        result["F1"] = round(f1, 4)
        result["MeanMatchedIoU"] = round(mean_iou, 4)

    return result


def _safe_float(val):
    """Converts numeric strings to float and '-' placeholders to 0.0."""
    try:
        return float(val)
    except (TypeError, ValueError):
        return 0.0


def _plot_multi_model_bars(ax, labels, model_series, title, ylabel, ylim_top, fmt="{:.3f}"):
    """Renders grouped bars for multiple models with non-overlapping value labels."""
    x = np.arange(len(labels))
    n_models = len(model_series)
    width = 0.78 / n_models
    palette = ["#0f766e", "#2563eb", "#64748b"]
    handles = []
    offset = ylim_top * 0.016

    for idx, (model_name, vals) in enumerate(model_series):
        shift = (idx - (n_models - 1) / 2.0) * width
        bars = ax.bar(
            x + shift,
            vals,
            width,
            label=model_name,
            color=palette[idx % len(palette)],
            edgecolor="#0f172a",
            linewidth=0.5,
        )
        handles.append(bars[0])
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + offset,
                fmt.format(h),
                ha="center",
                va="bottom",
                fontsize=7.0,
                fontweight="bold",
            )

    ax.set_title(title, fontweight="bold", fontsize=11, pad=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, ylim_top)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return handles


def plot_external_metrics(csv_path: Path, out_fig_path: Path):
    """Generates a 4-panel + summary-table figure from external_validation_metrics.csv."""
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"No rows found in {csv_path}")

    lookup = {(r["Cohort"], r["Model"]): r for r in rows}
    model_order = []
    for m in ["CASP-X (X-Nodule)", "CASP-NIH (CXR14)", "Baseline YOLOv5s"]:
        if any(r["Model"] == m for r in rows):
            model_order.append(m)
    if not model_order:
        model_order = list(dict.fromkeys(r["Model"] for r in rows))

    fig = plt.figure(figsize=(15.5, 13.0), dpi=300, facecolor="white")
    gs = GridSpec(3, 2, figure=fig, height_ratios=[1.0, 1.0, 1.02], hspace=0.42, wspace=0.20, top=0.885)

    # Panel A: VinDr-CXR
    ax_a = fig.add_subplot(gs[0, 0])
    det_metrics = ["Precision", "Recall", "F1", "MeanMatchedIoU"]
    det_labels = ["Precision", "Recall", "F1-Score", "Mean IoU"]
    handles = _plot_multi_model_bars(
        ax_a,
        det_labels,
        [(m, [_safe_float(lookup[("VinDr-CXR", m)][k]) for k in det_metrics]) for m in model_order],
        "A. VinDr-CXR (Chest X-Ray, n=1,026, imgsz=640)",
        "Score",
        0.78,
    )

    # Panel B: Lung-PET-CT-Dx
    ax_b = fig.add_subplot(gs[0, 1])
    _plot_multi_model_bars(
        ax_b,
        det_labels,
        [(m, [_safe_float(lookup[("Lung-PET-CT-Dx", m)][k]) for k in det_metrics]) for m in model_order],
        "B. Lung-PET-CT-Dx (Thoracic CT, n=1,200, imgsz=640)",
        "Score",
        0.78,
    )

    # Panel C: IQ-OTHNCCD Normal Controls
    ax_c = fig.add_subplot(gs[1, 0])
    iq_key = "IQ-OTHNCCD (Normal Controls)"
    _plot_multi_model_bars(
        ax_c,
        ["Specificity (TNR)", "False Alarm Rate"],
        [
            (
                m,
                [
                    _safe_float(lookup[(iq_key, m)]["Specificity"]),
                    _safe_float(lookup[(iq_key, m)]["FalseAlarmRate"]),
                ],
            )
            for m in model_order
        ],
        "C. IQ-OTHNCCD Normal Controls (Thoracic CT, n=416, imgsz=640)",
        "Rate",
        1.16,
    )

    # Panel D: Inference Throughput (FPS)
    ax_d = fig.add_subplot(gs[1, 1])
    cohorts_fps = ["VinDr-CXR", "Lung-PET-CT-Dx", iq_key]
    cohort_short = ["VinDr-CXR\n(640 px)", "Lung-PET-CT-Dx\n(640 px)", "IQ-OTHNCCD\n(640 px)"]
    max_fps = max(_safe_float(r["FPS"]) for r in rows)
    _plot_multi_model_bars(
        ax_d,
        cohort_short,
        [(m, [_safe_float(lookup[(c, m)]["FPS"]) for c in cohorts_fps]) for m in model_order],
        "D. Inference Throughput Across External Cohorts",
        "Frames Per Second (FPS)",
        max(30.0, max_fps * 1.22),
        fmt="{:.2f}",
    )

    # Bottom Panel E: Exact Verified Metrics Table
    ax_tbl = fig.add_subplot(gs[2, :])
    ax_tbl.axis("off")
    col_labels = ["Cohort", "Model", "Images", "ImgSz", "Precision", "Recall", "F1", "Mean IoU", "Specificity", "FAR", "FPS", "TP / FP / FN"]
    col_widths = [0.135, 0.145, 0.055, 0.05, 0.068, 0.065, 0.065, 0.072, 0.075, 0.065, 0.055, 0.15]
    table_data = []
    for r in rows:
        tp_fp_fn = f"FP = {r['FP']}" if r["Cohort"].startswith("IQ-OTHNCCD") else f"{r['TP']} / {r['FP']} / {r['FN']}"
        table_data.append([
            r["Cohort"].replace(" (Normal Controls)", " (Normal)"),
            r["Model"],
            r["Images"],
            r["ImgSz"],
            f"{float(r['Precision']):.4f}" if r["Precision"] != "-" else "—",
            f"{float(r['Recall']):.4f}" if r["Recall"] != "-" else "—",
            f"{float(r['F1']):.4f}" if r["F1"] != "-" else "—",
            f"{float(r['MeanMatchedIoU']):.4f}" if r["MeanMatchedIoU"] != "-" else "—",
            f"{float(r['Specificity']):.4f}" if r["Specificity"] != "-" else "—",
            f"{float(r['FalseAlarmRate']):.4f}" if r["FalseAlarmRate"] != "-" else "—",
            f"{float(r['FPS']):.2f}",
            tp_fp_fn,
        ])

    tbl = ax_tbl.table(cellText=table_data, colLabels=col_labels, colWidths=col_widths, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.1)
    tbl.scale(1.0, 1.42)
    for (row_idx, _col_idx), cell in tbl.get_celld().items():
        cell.set_edgecolor("#cbd5e1")
        if row_idx == 0:
            cell.set_facecolor("#0f172a")
            cell.set_text_props(color="white", fontweight="bold")
        elif row_idx % 2 == 1:
            cell.set_facecolor("#f8fafc")
        else:
            cell.set_facecolor("#ffffff")

    fig.legend(
        handles,
        model_order,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncol=len(model_order),
        frameon=True,
        fontsize=9.5,
    )

    fig.suptitle(
        "External Multi-Cohort Generalization Benchmark (Verified D:\\data Evaluation, 640x640)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
        color="#0f172a",
    )
    fig.text(
        0.5,
        0.953,
        "Evaluated at imgsz=640, conf_thres=0.25, NMS IoU=0.45, match IoU=0.50",
        ha="center",
        fontsize=9.5,
        color="#475569",
    )

    out_fig_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_fig_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved external validation figure to: {out_fig_path}")
    return out_fig_path


def main():
    parser = argparse.ArgumentParser(description="Run reproducible external validation for YOLOv5-CASP.")
    parser.add_argument("--cohort", default="all", choices=["all", *COHORT_SPECS.keys()])
    parser.add_argument("--weights", type=str, default="", help="Optional weights override")
    parser.add_argument("--baseline", action="store_true", help="Also evaluate CASP-NIH and Baseline YOLOv5s")
    parser.add_argument("--conf-thres", type=float, default=0.25)
    parser.add_argument("--iou-thres", type=float, default=0.45)
    parser.add_argument("--match-iou", type=float, default=0.50)
    parser.add_argument("--imgsz", type=int, default=0)
    parser.add_argument("--max-images", type=int, default=0, help="Limit images per cohort (0 = all)")
    parser.add_argument("--output-csv", type=str, default=str(WORKSPACE_DIR / "evaluation_results" / "external_validation_metrics.csv"))
    parser.add_argument("--output-fig", type=str, default=str(WORKSPACE_DIR / "evaluation_results" / "figure_external_validation_verified.png"))
    parser.add_argument("--plot-only", action="store_true", help="Generate figure from existing output CSV without re-running inference")
    args = parser.parse_args()

    out_path = Path(args.output_csv)
    fig_path = Path(args.output_fig)
    if args.plot_only:
        plot_external_metrics(out_path, fig_path)
        return

    cohorts = list(COHORT_SPECS.keys()) if args.cohort == "all" else [args.cohort]
    rows = []

    for key in cohorts:
        casp_w = Path(args.weights) if args.weights else COHORT_SPECS[key]["casp_weights"]
        rows.append(
            evaluate_cohort(
                key,
                casp_w,
                "CASP-X (X-Nodule)",
                conf_thres=args.conf_thres,
                iou_thres=args.iou_thres,
                match_iou=args.match_iou,
                imgsz_override=args.imgsz,
                max_images=args.max_images,
            )
        )
        if args.baseline and NIH_CASP_WEIGHTS.exists() and not args.weights:
            rows.append(
                evaluate_cohort(
                    key,
                    NIH_CASP_WEIGHTS,
                    "CASP-NIH (CXR14)",
                    conf_thres=args.conf_thres,
                    iou_thres=args.iou_thres,
                    match_iou=args.match_iou,
                    imgsz_override=args.imgsz,
                    max_images=args.max_images,
                )
            )
        if args.baseline and BASELINE_WEIGHTS.exists():
            rows.append(
                evaluate_cohort(
                    key,
                    BASELINE_WEIGHTS,
                    "Baseline YOLOv5s",
                    conf_thres=args.conf_thres,
                    iou_thres=args.iou_thres,
                    match_iou=args.match_iou,
                    imgsz_override=args.imgsz,
                    max_images=args.max_images,
                )
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved external validation metrics to: {out_path}")
    for r in rows:
        print(r)
    if args.cohort == "all" and args.baseline:
        plot_external_metrics(out_path, fig_path)


if __name__ == "__main__":
    main()
