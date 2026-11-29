"""
Saves visual detection examples, training/test curves, and CT comparison figures
for the 100-epoch 640x640 CASP-LUNA16 model into evaluation_results/casp_luna16_640/.
"""

import csv
import shutil
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import torch

WORKSPACE_DIR = Path(__file__).parent.parent.resolve()
YOLOV5_DIR = WORKSPACE_DIR / "yolov5"
for p in (str(WORKSPACE_DIR), str(YOLOV5_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from models.experimental import attempt_load
from src.evaluate_external import (
    COHORT_SPECS,
    IMAGE_EXTS,
    evaluate_cohort,
    load_yaml_dataset_paths,
    load_yolo_gt_boxes,
    match_predictions_greedy,
    run_single_image,
)
from src.utils import compute_iou
from utils.general import check_img_size

WEIGHTS_PATH = YOLOV5_DIR / "runs" / "train" / "casp_luna16_full_slices_run" / "weights" / "best.pt"
TRAIN_RUN_DIR = YOLOV5_DIR / "runs" / "train" / "casp_luna16_full_slices_run"
TEST_RUN_DIR = YOLOV5_DIR / "runs" / "val" / "casp_luna16_full_slices_test"
OUT_DIR = WORKSPACE_DIR / "evaluation_results" / "casp_luna16_640"


def copy_curves(out_dir: Path):
    """Copies training and held-out test plots into evaluation_results/casp_luna16_640/curves/."""
    curves_dir = out_dir / "curves"
    curves_dir.mkdir(parents=True, exist_ok=True)
    copies = [
        (TRAIN_RUN_DIR / "results.png", curves_dir / "train_results.png"),
        (TRAIN_RUN_DIR / "confusion_matrix.png", curves_dir / "train_confusion_matrix.png"),
        (TRAIN_RUN_DIR / "PR_curve.png", curves_dir / "train_PR_curve.png"),
        (TRAIN_RUN_DIR / "F1_curve.png", curves_dir / "train_F1_curve.png"),
        (TEST_RUN_DIR / "confusion_matrix.png", curves_dir / "test_confusion_matrix.png"),
        (TEST_RUN_DIR / "PR_curve.png", curves_dir / "test_PR_curve.png"),
        (TEST_RUN_DIR / "F1_curve.png", curves_dir / "test_F1_curve.png"),
        (TEST_RUN_DIR / "P_curve.png", curves_dir / "test_P_curve.png"),
        (TEST_RUN_DIR / "R_curve.png", curves_dir / "test_R_curve.png"),
    ]
    copied = []
    for src, dst in copies:
        if src.exists():
            shutil.copy2(src, dst)
            copied.append(dst.name)
    return copied


def draw_boxes_bgr(img_bgr: np.ndarray, gt_boxes, pred_boxes) -> np.ndarray:
    """Draws GT boxes in green and predicted boxes in red/orange onto a copy of img_bgr."""
    vis = img_bgr.copy()
    for x1, y1, x2, y2 in gt_boxes:
        p1 = (int(round(x1)), int(round(y1)))
        p2 = (int(round(x2)), int(round(y2)))
        cv2.rectangle(vis, p1, p2, (40, 220, 40), 2)
        cv2.putText(
            vis,
            "GT",
            (p1[0], max(14, p1[1] - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (40, 220, 40),
            1,
            cv2.LINE_AA,
        )

    for pred in pred_boxes:
        x1, y1, x2, y2, conf = pred
        p1 = (int(round(x1)), int(round(y1)))
        p2 = (int(round(x2)), int(round(y2)))
        cv2.rectangle(vis, p1, p2, (40, 60, 255), 2)
        best_iou = max((compute_iou(gt, pred[:4]) for gt in gt_boxes), default=0.0)
        lbl = f"Pred {conf:.2f}" + (f" IoU={best_iou:.2f}" if gt_boxes else "")
        ty = min(vis.shape[0] - 5, p2[1] + 14)
        cv2.putText(
            vis,
            lbl,
            (p1[0], ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (60, 120, 255),
            1,
            cv2.LINE_AA,
        )
    return vis


def collect_cohort_predictions(model, stride, device, img_dir: Path, lbl_dir: Path, imgsz=640, conf_thres=0.25):
    """Runs inference over a cohort directory and records per-image detection stats."""
    img_paths = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    records = []
    for img_path in img_paths:
        img0 = cv2.imread(str(img_path))
        if img0 is None:
            continue
        h, w = img0.shape[:2]
        gt_boxes = load_yolo_gt_boxes(lbl_dir / f"{img_path.stem}.txt", w, h)
        preds, _ = run_single_image(model, img0, imgsz, stride, device, conf_thres, iou_thres=0.45)
        matched_ious, fn, fp = match_predictions_greedy(gt_boxes, preds, iou_thres=0.50)
        records.append(
            {
                "path": img_path,
                "gt_boxes": gt_boxes,
                "preds": preds,
                "matched_ious": matched_ious,
                "tp": len(matched_ious),
                "fp": fp,
                "fn": fn,
                "max_conf": max((p[4] for p in preds), default=0.0),
                "best_iou": max(matched_ious, default=0.0),
            }
        )
    return records


def save_composite(records, titles, suptitle: str, individual_dir: Path, composite_path: Path, ncols=3):
    """Saves individual annotated PNGs plus a publication-ready composite grid."""
    individual_dir.mkdir(parents=True, exist_ok=True)
    n = len(records)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.8 * ncols, 4.9 * nrows), dpi=220, facecolor="white")
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, (rec, title) in enumerate(zip(records, titles)):
        img_bgr = cv2.imread(str(rec["path"]))
        vis_bgr = draw_boxes_bgr(img_bgr, rec["gt_boxes"], rec["preds"])
        cv2.imwrite(str(individual_dir / f"{idx + 1:02d}_{rec['path'].stem}.png"), vis_bgr)

        vis_rgb = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)
        ax = axes_flat[idx]
        ax.imshow(vis_rgb)
        ax.set_title(title, fontsize=9.5, fontweight="bold", pad=6)
        ax.axis("off")

    for ax in axes_flat[n:]:
        ax.axis("off")

    legend_handles = [
        patches.Patch(edgecolor="#28dc28", facecolor="none", linewidth=2, label="Ground Truth (GT)"),
        patches.Patch(edgecolor="#ff3c28", facecolor="none", linewidth=2, label="CASP-LUNA16-640 Prediction (conf >= 0.25)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=2,
        frameon=True,
        fontsize=9.5,
    )
    fig.suptitle(suptitle, fontsize=13, fontweight="bold", y=0.985, color="#0f172a")
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(composite_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_ct_comparison(out_path: Path, luna_pet_metrics: dict, luna_iq_metrics: dict):
    """Generates a comparative CT chart combining external_validation_metrics.csv and CASP-LUNA16-640."""
    csv_path = WORKSPACE_DIR / "evaluation_results" / "external_validation_metrics.csv"
    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    lookup = {(r["Cohort"], r["Model"]): r for r in rows}
    lookup[("Lung-PET-CT-Dx", "CASP-LUNA16-640")] = luna_pet_metrics
    lookup[("IQ-OTHNCCD (Normal Controls)", "CASP-LUNA16-640")] = luna_iq_metrics

    model_order = [
        "CASP-LUNA16-640",
        "CASP-X (X-Nodule)",
        "CASP-NIH (CXR14)",
        "Baseline YOLOv5s",
    ]
    palette = ["#0284c7", "#0f766e", "#2563eb", "#64748b"]

    fig = plt.figure(figsize=(15.5, 9.6), dpi=300, facecolor="white")
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.15, 0.9], hspace=0.38, wspace=0.22, top=0.84)

    # Panel A: Lung-PET-CT-Dx
    ax_a = fig.add_subplot(gs[0, 0])
    det_metrics = ["Precision", "Recall", "F1", "MeanMatchedIoU"]
    det_labels = ["Precision", "Recall", "F1-Score", "Mean IoU"]
    x = np.arange(len(det_labels))
    width = 0.80 / len(model_order)
    handles = []
    for idx, m in enumerate(model_order):
        vals = [float(lookup[("Lung-PET-CT-Dx", m)][k]) for k in det_metrics]
        shift = (idx - (len(model_order) - 1) / 2.0) * width
        bars = ax_a.bar(x + shift, vals, width, label=m, color=palette[idx], edgecolor="#0f172a", linewidth=0.5)
        handles.append(bars[0])
        for bar in bars:
            h = bar.get_height()
            ax_a.text(bar.get_x() + bar.get_width() / 2.0, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold")
    ax_a.set_title("A. Lung-PET-CT-Dx Zero-Shot Detection (n=1,200, 640x640)", fontweight="bold", fontsize=11, pad=10)
    ax_a.set_ylabel("Score", fontsize=10)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(det_labels, fontsize=9.5, fontweight="bold")
    ax_a.set_ylim(0, 0.80)
    ax_a.grid(axis="y", linestyle="--", alpha=0.45)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    # Panel B: IQ-OTHNCCD Normal Controls
    ax_b = fig.add_subplot(gs[0, 1])
    iq_key = "IQ-OTHNCCD (Normal Controls)"
    iq_labels = ["Specificity (TNR)", "False Alarm Rate (FAR)"]
    x_iq = np.arange(len(iq_labels))
    for idx, m in enumerate(model_order):
        vals = [float(lookup[(iq_key, m)]["Specificity"]), float(lookup[(iq_key, m)]["FalseAlarmRate"])]
        shift = (idx - (len(model_order) - 1) / 2.0) * width
        bars = ax_b.bar(x_iq + shift, vals, width, color=palette[idx], edgecolor="#0f172a", linewidth=0.5)
        for bar in bars:
            h = bar.get_height()
            ax_b.text(bar.get_x() + bar.get_width() / 2.0, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax_b.set_title("B. IQ-OTHNCCD Normal CT Specificity (n=416, 640x640)", fontweight="bold", fontsize=11, pad=10)
    ax_b.set_ylabel("Rate", fontsize=10)
    ax_b.set_xticks(x_iq)
    ax_b.set_xticklabels(iq_labels, fontsize=9.5, fontweight="bold")
    ax_b.set_ylim(0, 1.12)
    ax_b.grid(axis="y", linestyle="--", alpha=0.45)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    # Bottom Panel C: Summary Table
    ax_tbl = fig.add_subplot(gs[1, :])
    ax_tbl.axis("off")
    col_labels = ["Cohort", "Model", "Images", "Precision", "Recall", "F1", "Mean IoU", "Specificity", "FAR", "TP / FP / FN"]
    col_widths = [0.16, 0.16, 0.06, 0.075, 0.07, 0.07, 0.08, 0.085, 0.07, 0.17]
    table_data = []
    for cohort in ["Lung-PET-CT-Dx", iq_key]:
        for m in model_order:
            r = lookup[(cohort, m)]
            tp_fp_fn = f"FP = {r['FP']}" if cohort == iq_key else f"{r['TP']} / {r['FP']} / {r['FN']}"
            table_data.append([
                cohort.replace(" (Normal Controls)", " (Normal)"),
                m,
                str(r["Images"]),
                f"{float(r['Precision']):.4f}" if str(r["Precision"]) != "-" else "—",
                f"{float(r['Recall']):.4f}" if str(r["Recall"]) != "-" else "—",
                f"{float(r['F1']):.4f}" if str(r["F1"]) != "-" else "—",
                f"{float(r['MeanMatchedIoU']):.4f}" if str(r["MeanMatchedIoU"]) != "-" else "—",
                f"{float(r['Specificity']):.4f}" if str(r["Specificity"]) != "-" else "—",
                f"{float(r['FalseAlarmRate']):.4f}" if str(r["FalseAlarmRate"]) != "-" else "—",
                tp_fp_fn,
            ])

    tbl = ax_tbl.table(cellText=table_data, colLabels=col_labels, colWidths=col_widths, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.3)
    tbl.scale(1.0, 1.45)
    for (row_idx, _col_idx), cell in tbl.get_celld().items():
        cell.set_edgecolor("#cbd5e1")
        if row_idx == 0:
            cell.set_facecolor("#0f172a")
            cell.set_text_props(color="white", fontweight="bold")
        elif row_idx in (1, 5):
            cell.set_facecolor("#e0f2fe")
        elif row_idx % 2 == 1:
            cell.set_facecolor("#f8fafc")
        else:
            cell.set_facecolor("#ffffff")

    fig.legend(handles, model_order, loc="upper center", bbox_to_anchor=(0.5, 0.91), ncol=4, frameon=True, fontsize=9.5)
    fig.suptitle(
        "External Thoracic CT Generalization: CASP-LUNA16-640 vs. Prior Checkpoints (640x640, conf=0.25)",
        fontsize=13.5,
        fontweight="bold",
        y=0.97,
        color="#0f172a",
    )
    fig.text(
        0.5,
        0.015,
        "CASP-LUNA16-640 trained 100 epochs on 512x512 LUNA16 axial CT slices (-600/1500 HU) at 640x640 (batch=8, SGD, lr0=0.1; matching baseline hyperparameters).",
        ha="center",
        fontsize=8.5,
        style="italic",
        color="#475569",
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    copied = copy_curves(OUT_DIR)
    print(f"Copied {len(copied)} curve/confusion plots to {OUT_DIR / 'curves'}")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = attempt_load(str(WEIGHTS_PATH), device=device, inplace=True, fuse=True)
    model.eval()
    stride = int(model.stride.max())
    imgsz = check_img_size(640, s=stride)

    # 1. Held-out LUNA16 Test Split (216 images)
    luna_img_dir, luna_lbl_dir = load_yaml_dataset_paths(WORKSPACE_DIR / "data" / "luna16_full_slices.yaml")
    luna_test_img_dir = luna_img_dir.parent / "test"
    luna_test_lbl_dir = luna_lbl_dir.parent / "test"
    luna_recs = collect_cohort_predictions(model, stride, device, luna_test_img_dir, luna_test_lbl_dir, imgsz=imgsz)

    luna_tp_clean = sorted([r for r in luna_recs if r["tp"] >= 1 and r["fp"] == 0], key=lambda r: (r["best_iou"], r["max_conf"]), reverse=True)
    luna_tp_any = sorted([r for r in luna_recs if r["tp"] >= 1], key=lambda r: (r["best_iou"], r["max_conf"]), reverse=True)
    luna_tn = [r for r in luna_recs if not r["gt_boxes"] and not r["preds"]]
    luna_pick = []
    seen = set()
    for r in (luna_tp_clean[:4] + luna_tp_any):
        if len(luna_pick) >= 5:
            break
        if r["path"] not in seen:
            seen.add(r["path"])
            luna_pick.append(r)
    if luna_tn:
        luna_pick.append(luna_tn[0])

    luna_titles = []
    for r in luna_pick:
        short_id = f"...{r['path'].stem[-22:]}" if len(r["path"].stem) > 22 else r["path"].stem
        if not r["gt_boxes"] and not r["preds"]:
            luna_titles.append(f"{short_id}\nTrue Negative (0 FP)")
        else:
            luna_titles.append(f"{short_id}\nTP={r['tp']} FP={r['fp']} IoU={r['best_iou']:.2f} Conf={r['max_conf']:.2f}")

    save_composite(
        luna_pick,
        luna_titles,
        "CASP-LUNA16-640 Held-Out Test Detections (LUNA16 Full Axial Slices, 640x640)",
        OUT_DIR / "luna16_test",
        OUT_DIR / "luna16_test_detections.png",
        ncols=3,
    )
    print(f"Saved LUNA16 test detection composite & {len(luna_pick)} individual images.")

    # 2. External Lung-PET-CT-Dx (1,200 images)
    pet_img_dir, pet_lbl_dir = load_yaml_dataset_paths(COHORT_SPECS["lung_pet_ct"]["yaml"])
    pet_recs = collect_cohort_predictions(model, stride, device, pet_img_dir, pet_lbl_dir, imgsz=imgsz)
    pet_tp_clean = sorted([r for r in pet_recs if r["tp"] >= 1 and r["fp"] == 0], key=lambda r: (r["best_iou"], r["max_conf"]), reverse=True)
    pet_tp_any = sorted([r for r in pet_recs if r["tp"] >= 1], key=lambda r: (r["best_iou"], r["max_conf"]), reverse=True)
    pet_pick = []
    seen_pet = set()
    for r in (pet_tp_clean + pet_tp_any):
        if len(pet_pick) >= 6:
            break
        if r["path"] not in seen_pet:
            seen_pet.add(r["path"])
            pet_pick.append(r)

    pet_titles = [
        f"{r['path'].stem.split('_')[0]}_{r['path'].stem.split('_')[1]}_{r['path'].stem[-10:]}\nTP={r['tp']} FP={r['fp']} IoU={r['best_iou']:.2f} Conf={r['max_conf']:.2f}"
        for r in pet_pick
    ]
    save_composite(
        pet_pick,
        pet_titles,
        "CASP-LUNA16-640 Zero-Shot External Detections (Lung-PET-CT-Dx, 640x640)",
        OUT_DIR / "lung_pet_ct",
        OUT_DIR / "lung_pet_ct_detections.png",
        ncols=3,
    )
    print(f"Saved Lung-PET-CT-Dx detection composite & {len(pet_pick)} individual images.")

    # 3. External IQ-OTHNCCD Normal Controls (416 empty-label normal slices)
    iq_img_dir, iq_lbl_dir = load_yaml_dataset_paths(COHORT_SPECS["iq_othnccd"]["yaml"])
    iq_all_recs = collect_cohort_predictions(model, stride, device, iq_img_dir, iq_lbl_dir, imgsz=imgsz)
    iq_recs = [r for r in iq_all_recs if not r["gt_boxes"]]
    iq_tn = [r for r in iq_recs if not r["preds"]]
    iq_fp = sorted([r for r in iq_recs if r["preds"]], key=lambda r: r["max_conf"], reverse=True)
    iq_pick = iq_tn[:3] + (iq_fp[:1] if iq_fp else iq_tn[3:4])
    iq_titles = [
        f"{r['path'].stem[:24]}\nTrue Negative (0 FP)" if not r["preds"]
        else f"{r['path'].stem[:24]}\nFalse Alarm ({len(r['preds'])} FP, Conf={r['max_conf']:.2f})"
        for r in iq_pick
    ]
    save_composite(
        iq_pick,
        iq_titles,
        "CASP-LUNA16-640 Zero-Shot Specificity Check (IQ-OTHNCCD Normal CT, 640x640)",
        OUT_DIR / "iq_othnccd",
        OUT_DIR / "iq_othnccd_normal_checks.png",
        ncols=2,
    )
    print(f"Saved IQ-OTHNCCD normal check composite & {len(iq_pick)} individual images (from {len(iq_recs)} normal slices).")

    # 4. External CT Comparison Figure (computed via evaluate_cohort for exact parity)
    luna_pet_metrics = evaluate_cohort("lung_pet_ct", WEIGHTS_PATH, "CASP-LUNA16-640")
    luna_iq_metrics = evaluate_cohort("iq_othnccd", WEIGHTS_PATH, "CASP-LUNA16-640")
    plot_ct_comparison(OUT_DIR / "figure_ct_comparison_casp_luna16.png", luna_pet_metrics, luna_iq_metrics)
    print(f"Saved external CT comparison figure to {OUT_DIR / 'figure_ct_comparison_casp_luna16.png'}")


if __name__ == "__main__":
    main()
