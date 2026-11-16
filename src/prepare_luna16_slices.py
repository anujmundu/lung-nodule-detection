"""
Extracts 512x512 full axial CT slices with -600/1500 HU lung windowing from
data/raw/subset0..subset9 and data/raw/annotations.csv into data/luna16_full_slices/
with patient-level (seriesuid) train/val/test splits for YOLOv5-CASP training.
"""

import argparse
import collections
import csv
import random
from pathlib import Path

import cv2
import numpy as np
import SimpleITK as sitk


WORKSPACE_DIR = Path(__file__).parent.parent.resolve()


def apply_lung_window(slice_hu: np.ndarray, wl: float = -600.0, ww: float = 1500.0) -> np.ndarray:
    """Applies standard pulmonary HU windowing ([-1350, +150] HU -> [0, 255] uint8)."""
    hu_min = wl - ww / 2.0
    hu_max = wl + ww / 2.0
    norm = np.clip((slice_hu.astype(np.float32) - hu_min) / (hu_max - hu_min), 0.0, 1.0)
    return (norm * 255.0).round().astype(np.uint8)


def find_mhd_index(raw_dir: Path) -> dict:
    """Maps LUNA16 seriesuid -> .mhd Path across subset0..subset9."""
    index = {}
    for subset in sorted(raw_dir.glob("subset*")):
        if not subset.is_dir():
            continue
        for mhd in subset.glob("*.mhd"):
            index[mhd.stem] = mhd
    return index


def load_annotations_by_series(csv_path: Path) -> dict:
    """Reads LUNA16 annotations.csv grouped by seriesuid."""
    grouped = collections.defaultdict(list)
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            grouped[row["seriesuid"].strip()].append(
                (
                    float(row["coordX"]),
                    float(row["coordY"]),
                    float(row["coordZ"]),
                    float(row["diameter_mm"]),
                )
            )
    return grouped


def extract_luna16_slices(
    raw_dir: Path,
    out_dir: Path,
    yaml_path: Path,
    target_size: int = 512,
    wl: float = -600.0,
    ww: float = 1500.0,
    neg_ratio: float = 0.25,
    seed: int = 42,
):
    """Extracts windowed 512x512 axial slices and YOLO labels split by seriesuid."""
    rng = random.Random(seed)
    mhd_index = find_mhd_index(raw_dir)
    ann_by_series = load_annotations_by_series(raw_dir / "annotations.csv")

    series_ids = sorted(s for s in ann_by_series if s in mhd_index)
    if not series_ids:
        raise RuntimeError(f"No matching .mhd scans found in {raw_dir}")

    rng.shuffle(series_ids)
    n_total = len(series_ids)
    n_train = int(round(0.70 * n_total))
    n_val = int(round(0.15 * n_total))
    split_map = {}
    for idx, sid in enumerate(series_ids):
        if idx < n_train:
            split_map[sid] = "train"
        elif idx < n_train + n_val:
            split_map[sid] = "val"
        else:
            split_map[sid] = "test"

    for split in ("train", "val", "test"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    counts = collections.Counter()
    sample_vis = []

    for s_idx, sid in enumerate(series_ids, 1):
        split = split_map[sid]
        itk_img = sitk.ReadImage(str(mhd_index[sid]))
        vol = sitk.GetArrayFromImage(itk_img)  # [Z, H, W]
        num_z, h, w = vol.shape
        spacing = itk_img.GetSpacing()  # (sx, sy, sz)

        slice_boxes = collections.defaultdict(list)
        nodule_z_set = set()
        for cx_mm, cy_mm, cz_mm, diam_mm in ann_by_series[sid]:
            ix, iy, iz = itk_img.TransformPhysicalPointToContinuousIndex((cx_mm, cy_mm, cz_mm))
            z_idx = max(0, min(num_z - 1, int(round(iz))))
            nodule_z_set.add(z_idx)

            cx_norm = np.clip(ix / float(w), 0.0, 1.0)
            cy_norm = np.clip(iy / float(h), 0.0, 1.0)
            bw_norm = np.clip((diam_mm / abs(spacing[0])) / float(w), 4.0 / w, 1.0)
            bh_norm = np.clip((diam_mm / abs(spacing[1])) / float(h), 4.0 / h, 1.0)
            slice_boxes[z_idx].append((cx_norm, cy_norm, bw_norm, bh_norm))

        # Save positive nodule slices
        for z_idx, boxes in slice_boxes.items():
            img_u8 = apply_lung_window(vol[z_idx], wl=wl, ww=ww)
            if (h, w) != (target_size, target_size):
                img_u8 = cv2.resize(img_u8, (target_size, target_size), interpolation=cv2.INTER_LINEAR)

            stem = f"{sid}_z{z_idx:04d}"
            img_path = out_dir / "images" / split / f"{stem}.png"
            lbl_path = out_dir / "labels" / split / f"{stem}.txt"
            cv2.imwrite(str(img_path), img_u8)
            with open(lbl_path, "w", encoding="utf-8") as f_lbl:
                for cx_n, cy_n, bw_n, bh_n in boxes:
                    f_lbl.write(f"0 {cx_n:.6f} {cy_n:.6f} {bw_n:.6f} {bh_n:.6f}\n")

            counts[f"{split}_pos_imgs"] += 1
            counts[f"{split}_boxes"] += len(boxes)
            if len(sample_vis) < 6 and split == "train":
                sample_vis.append((img_u8, boxes, stem))

        # Add negative background lung slices far from any annotated nodule
        if neg_ratio > 0 and num_z > 30:
            z_lo, z_hi = int(0.15 * num_z), int(0.85 * num_z)
            safe_zs = [
                z for z in range(z_lo, z_hi)
                if all(abs(z - nz) >= 12 for nz in nodule_z_set)
            ]
            if safe_zs and rng.random() < neg_ratio * len(slice_boxes):
                neg_z = rng.choice(safe_zs)
                img_u8 = apply_lung_window(vol[neg_z], wl=wl, ww=ww)
                if (h, w) != (target_size, target_size):
                    img_u8 = cv2.resize(img_u8, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
                stem = f"{sid}_z{neg_z:04d}_neg"
                cv2.imwrite(str(out_dir / "images" / split / f"{stem}.png"), img_u8)
                (out_dir / "labels" / split / f"{stem}.txt").write_text("", encoding="utf-8")
                counts[f"{split}_neg_imgs"] += 1

        if s_idx % 100 == 0 or s_idx == n_total:
            print(f"[{s_idx}/{n_total}] Extracted scans... ({dict(counts)})")

    yaml_text = (
        f"path: {out_dir.relative_to(WORKSPACE_DIR).as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "nc: 1\n"
        "names: ['nodule']\n"
    )
    yaml_path.write_text(yaml_text, encoding="utf-8")
    print(f"Wrote YOLO dataset YAML: {yaml_path}")

    # Save visual sanity check grid
    if sample_vis:
        tiles = []
        for img_u8, boxes, stem in sample_vis:
            vis = cv2.cvtColor(img_u8, cv2.COLOR_GRAY2BGR)
            vh, vw = vis.shape[:2]
            for cx_n, cy_n, bw_n, bh_n in boxes:
                x1 = int((cx_n - bw_n / 2.0) * vw)
                y1 = int((cy_n - bh_n / 2.0) * vh)
                x2 = int((cx_n + bw_n / 2.0) * vw)
                y2 = int((cy_n + bh_n / 2.0) * vh)
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(vis, stem[-14:], (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
            tiles.append(vis)
        while len(tiles) < 6:
            tiles.append(np.zeros((target_size, target_size, 3), dtype=np.uint8))
        grid = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:6])])
        vis_out = WORKSPACE_DIR / "evaluation_results" / "luna16_full_slices_sample_check.png"
        cv2.imwrite(str(vis_out), grid)
        print(f"Saved visual sanity check grid: {vis_out}")


def main():
    parser = argparse.ArgumentParser(description="Extract 512x512 lung-windowed axial CT slices from LUNA16.")
    parser.add_argument("--raw-dir", type=Path, default=WORKSPACE_DIR / "data" / "raw")
    parser.add_argument("--out-dir", type=Path, default=WORKSPACE_DIR / "data" / "luna16_full_slices")
    parser.add_argument("--yaml-path", type=Path, default=WORKSPACE_DIR / "data" / "luna16_full_slices.yaml")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--wl", type=float, default=-600.0)
    parser.add_argument("--ww", type=float, default=1500.0)
    parser.add_argument("--neg-ratio", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    extract_luna16_slices(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        yaml_path=args.yaml_path,
        target_size=args.size,
        wl=args.wl,
        ww=args.ww,
        neg_ratio=args.neg_ratio,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
