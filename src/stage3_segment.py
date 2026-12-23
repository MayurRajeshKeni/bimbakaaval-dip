"""Stage 3: Adaptive morphological watershed, guarded B_guard & unified handoff bundles.

Implements Algorithm 2 (BimbaKaaval BCSE403L Review 1 Report, Section 3.4) and
produces the unified per-scan `.npz` handoff bundles for Stages 4-5:
- Normal scans (94 retained BUSI): standardized central 50%x50% ROI (64, 64, 128, 128).
- Lesion scans (525 BUSI + 252 BrEaST):
    Gaussian adaptive threshold (blockSize=35, THRESH_BINARY_INV) -> valid sector mask
    -> MorphOpen(disk(3)) -> MorphClose(disk(5)) -> distance-transform seeds
    -> marker-controlled watershed on Sobel gradient -> unsupervised primary lesion selection.
- Corner-clamped m=4 px guard box (fixes Algorithm 2 line 10 edge shift):
    x1 = max(0, x - m), y1 = max(0, y - m), x2 = min(256, x + w + m), y2 = min(256, y + h + m).
- Evaluates Auto-Watershed ROI vs radiologist GT-ROI (Dice, IoU) honestly across
  all 777 retained lesion scans (outputs/tables/exp2_seg_dice.csv).
- Writes unified handoff bundles under data/processed/bundles/{BUSI,BrEaST}/<scan_id>.npz
  using float32 [0,1] images, uint8 {0,1} masks, and int32 (x,y,w,h) boxes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.filters import sobel
from skimage.morphology import disk
from skimage.segmentation import watershed
from tqdm import tqdm

IMG_SIZE = 256
NORMAL_ROI_XYWH = (64, 64, 128, 128)

# Okabe-Ito publication palette (Design.md)
COLOR_PRIMARY = "#0072B2"
COLOR_ALERT = "#D55E00"
COLOR_BASE = "#009E73"
COLOR_WARN = "#E69F00"
COLOR_NEUTRAL = "#6B7280"
COLOR_ACCENT = "#CC79A7"


def binary_rect_mask(size: int, bbox_xywh: tuple[int, int, int, int]) -> np.ndarray:
    """Create binary uint8 mask with 1s inside (x, y, w, h)."""
    mask = np.zeros((size, size), dtype=np.uint8)
    x, y, w, h = bbox_xywh
    if w <= 0 or h <= 0:
        return mask
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(size, x + w)
    y2 = min(size, y + h)
    mask[y1:y2, x1:x2] = 1
    return mask


def compute_tight_bbox(mask_u8: np.ndarray) -> tuple[int, int, int, int]:
    """Tight (x, y, w, h) bounding box of non-zero pixels."""
    ys, xs = np.nonzero(mask_u8 > 0)
    if xs.size == 0:
        return (-1, -1, -1, -1)
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    return (x1, y1, x2 - x1 + 1, y2 - y1 + 1)


def compute_guard_bbox(
    bbox_xywh: tuple[int, int, int, int], margin: int = 4, size: int = IMG_SIZE
) -> tuple[int, int, int, int]:
    """Corner-clamped guard bounding box (Algorithm 2 fix)."""
    x, y, w, h = bbox_xywh
    if w <= 0 or h <= 0:
        return (-1, -1, -1, -1)
    x1 = max(0, x - margin)
    y1 = max(0, y - margin)
    x2 = min(size, x + w + margin)
    y2 = min(size, y + h + margin)
    return (x1, y1, x2 - x1, y2 - y1)


def compute_dice_iou(pred_u8: np.ndarray, gt_u8: np.ndarray) -> tuple[float, float]:
    """Compute binary Dice coefficient and IoU."""
    p = pred_u8 > 0
    g = gt_u8 > 0
    inter = int(np.logical_and(p, g).sum())
    sum_pg = int(p.sum() + g.sum())
    union = int(np.logical_or(p, g).sum())
    dice = (2.0 * inter / sum_pg) if sum_pg > 0 else 1.0
    iou = (inter / union) if union > 0 else 1.0
    return dice, iou


def segment_watershed_roi(
    img_final_u8: np.ndarray,
    img_raw_u8: np.ndarray,
    is_normal: bool,
    block_size: int = 35,
    adaptive_c: int = 10,
    fg_dist_frac: float = 0.25,
    guard_margin: int = 4,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int], tuple[int, int, int, int], bool]:
    """Run Algorithm 2 ROI/NROI partitioning.

    Returns (m_roi_u8, m_nroi_u8, bbox_xywh, guard_xywh, fallback_used).
    Strictly unsupervised on lesion scans (never accesses GT masks).
    """
    h, w = img_final_u8.shape
    if is_normal:
        bbox = NORMAL_ROI_XYWH
        m_roi = binary_rect_mask(h, bbox)
        guard = compute_guard_bbox(bbox, margin=guard_margin, size=h)
        m_nroi = (1 - binary_rect_mask(h, guard)).astype(np.uint8)
        return m_roi, m_nroi, bbox, guard, False

    # Adaptive Gaussian threshold targeting hypoechoic (dark) breast masses
    bw = cv2.adaptiveThreshold(
        img_final_u8,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block_size,
        adaptive_c,
    )
    # Exclude pure-black curved sector borders (e.g., BrEaST scans)
    valid_sector = (img_raw_u8 > 5).astype(np.uint8)
    valid_sector = cv2.erode(valid_sector, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    bw = cv2.bitwise_and(bw, bw, mask=valid_sector)

    k_open = disk(3).astype(np.uint8)
    k_close = disk(5).astype(np.uint8)
    bw_clean = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k_open)
    bw_clean = cv2.morphologyEx(bw_clean, cv2.MORPH_CLOSE, k_close)
    bw_bool = bw_clean > 0

    best_mask: np.ndarray | None = None
    if int(bw_bool.sum()) >= 64:
        dist = ndi.distance_transform_edt(bw_bool)
        max_dist = float(dist.max())
        if max_dist > 0.0:
            sure_fg = (dist > fg_dist_frac * max_dist).astype(np.uint8)
            num_fg, fg_labels = cv2.connectedComponents(sure_fg)
            markers = np.zeros_like(bw_bool, dtype=np.int32)
            sure_bg = cv2.dilate(bw_clean, k_close) == 0
            markers[sure_bg] = 1
            markers[fg_labels > 0] = fg_labels[fg_labels > 0] + 1

            grad = sobel(img_final_u8.astype(np.float32) / 255.0)
            ws_labels = watershed(grad, markers)

            cy, cx = h * 0.45, w * 0.50
            best_score = -1.0
            for require_interior in (True, False):
                for lbl in range(2, num_fg + 2):
                    comp = ws_labels == lbl
                    area = int(comp.sum())
                    if area < 64 or area > int(0.60 * h * w):
                        continue
                    if require_interior and (
                        bool(np.any(comp[:4, :]))
                        or bool(np.any(comp[-4:, :]))
                    ):
                        continue
                    ys, xs = np.nonzero(comp)
                    dy = (float(ys.mean()) - cy) / (0.35 * h)
                    dx = (float(xs.mean()) - cx) / (0.35 * w)
                    spatial_prior = float(np.exp(-0.5 * (dx * dx + dy * dy)))
                    dark_gain = max(0.05, 1.0 - float(img_final_u8[comp].mean()) / 255.0)
                    score = (area ** 0.45) * spatial_prior * dark_gain
                    if score > best_score:
                        best_score = score
                        best_mask = comp.astype(np.uint8)
                if best_mask is not None:
                    break

    fallback_used = False
    if best_mask is None or int(best_mask.sum()) == 0:
        fallback_used = True
        bbox = NORMAL_ROI_XYWH
        m_roi = binary_rect_mask(h, bbox)
    else:
        m_roi = (best_mask > 0).astype(np.uint8)
        bbox = compute_tight_bbox(m_roi)

    guard = compute_guard_bbox(bbox, margin=guard_margin, size=h)
    m_nroi = (1 - binary_rect_mask(h, guard)).astype(np.uint8)
    return m_roi, m_nroi, bbox, guard, fallback_used


def plot_exp2_roi_guard_overlay(
    examples: list[dict[str, Any]], seg_df: pd.DataFrame, out_path: Path
) -> None:
    """Create publication-ready Exp 2 watershed vs GT + guard-box overlay figure."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#111827", "axes.linewidth": 0.8})

    fig = plt.figure(figsize=(7.16, 4.35), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 0.95], hspace=0.45, wspace=0.28)

    for idx, ex in enumerate(examples[:4]):
        ax = fig.add_subplot(gs[0, idx])
        ax.imshow(ex["img_final"], cmap="gray", vmin=0.0, vmax=1.0)
        if not ex["is_normal"]:
            ax.contour(ex["m_roi_gt"], levels=[0.5], colors=[COLOR_BASE], linewidths=1.1)
        ax.contour(ex["m_roi_auto"], levels=[0.5], colors=[COLOR_PRIMARY], linewidths=1.0, linestyles="--")
        gx, gy, gw, gh = ex["guard_auto"]
        if gw > 0 and gh > 0:
            rect = patches.Rectangle(
                (gx, gy), gw, gh, linewidth=1.0, edgecolor=COLOR_ALERT, facecolor="none", linestyle="-"
            )
            ax.add_patch(rect)
        title_line = ex["label"]
        if not ex["is_normal"]:
            title_line += f"\nDice={ex['dice']:.2f}"
        ax.set_title(title_line, fontsize=7.6, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

    # Legend strip below top row via invisible handle axes inside bottom plots
    les = seg_df[~seg_df["is_normal"]]
    ax_h1 = fig.add_subplot(gs[1, 0:2])
    bins = np.linspace(0, 1, 21)
    busi_d = les[les["dataset"] == "BUSI"]["dice"]
    br_d = les[les["dataset"] == "BrEaST"]["dice"]
    ax_h1.hist(busi_d, bins=bins, alpha=0.65, color=COLOR_PRIMARY, label=f"BUSI (n={len(busi_d)}, med={busi_d.median():.2f})")
    ax_h1.hist(br_d, bins=bins, alpha=0.65, color=COLOR_ACCENT, label=f"BrEaST (n={len(br_d)}, med={br_d.median():.2f})")
    ax_h1.set_xlabel("Auto-Watershed Dice vs. GT", fontsize=8.0)
    ax_h1.set_ylabel("Lesion Scans", fontsize=8.0)
    ax_h1.set_title("(e) Classical Watershed Dice Distribution", fontsize=8.6, fontweight="bold")
    ax_h1.tick_params(labelsize=7.5)
    ax_h1.grid(axis="y", linestyle="--", color="#E5E7EB", linewidth=0.6)
    ax_h1.set_axisbelow(True)
    ax_h1.legend(fontsize=6.9, frameon=False)
    ax_h1.spines["top"].set_visible(False)
    ax_h1.spines["right"].set_visible(False)

    ax_h2 = fig.add_subplot(gs[1, 2:4])
    ax_h2.hist(les["gt_nroi_area_frac"], bins=np.linspace(0, 1, 21), alpha=0.65, color=COLOR_BASE, label=f"GT-ROI NROI (med={les['gt_nroi_area_frac'].median():.2f})")
    ax_h2.hist(les["auto_nroi_area_frac"], bins=np.linspace(0, 1, 21), alpha=0.60, color=COLOR_WARN, label=f"Auto-ROI NROI (med={les['auto_nroi_area_frac'].median():.2f})")
    ax_h2.set_xlabel("Guarded NROI Area Fraction (m=4 px)", fontsize=8.0)
    ax_h2.set_ylabel("Lesion Scans", fontsize=8.0)
    ax_h2.set_title("(f) Remaining NROI Capacity Outside B_guard", fontsize=8.6, fontweight="bold")
    ax_h2.tick_params(labelsize=7.5)
    ax_h2.grid(axis="y", linestyle="--", color="#E5E7EB", linewidth=0.6)
    ax_h2.set_axisbelow(True)
    ax_h2.legend(fontsize=6.9, frameon=False)
    ax_h2.spines["top"].set_visible(False)
    ax_h2.spines["right"].set_visible(False)

    # Compact color legend for top overlays
    handles = [
        patches.Patch(edgecolor=COLOR_BASE, facecolor="none", linewidth=1.3, label="GT-ROI contour"),
        patches.Patch(edgecolor=COLOR_PRIMARY, facecolor="none", linewidth=1.3, linestyle="--", label="Auto-Watershed contour"),
        patches.Patch(edgecolor=COLOR_ALERT, facecolor="none", linewidth=1.3, label="B_guard (m=4 px)"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=7.4, frameon=False, bbox_to_anchor=(0.5, 0.995))
    fig.subplots_adjust(left=0.075, right=0.98, top=0.835, bottom=0.115)
    fig.savefig(out_path, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="BimbaKaaval Stage 3: watershed segmentation & handoff bundles.")
    parser.add_argument("--manifest", type=Path, default=Path("data/splits/manifest.csv"))
    parser.add_argument("--restored-dir", type=Path, default=Path("data/processed/restored"))
    parser.add_argument("--bundles-dir", type=Path, default=Path("data/processed/bundles"))
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--block-size", type=int, default=35, help="Adaptive threshold blockSize (default: 35)")
    parser.add_argument("--adaptive-c", type=int, default=10, help="Adaptive threshold C constant (default: 10)")
    parser.add_argument("--guard-margin", type=int, default=4, help="Guard margin m in px (default: 4)")
    parser.add_argument("--skip-plots", action="store_true")
    parser.add_argument("--json-summary", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.block_size < 3 or args.block_size % 2 == 0 or args.guard_margin < 0:
        print("Error: --block-size must be odd >= 3 and --guard-margin >= 0", file=sys.stderr)
        return 2

    if not args.manifest.exists():
        print(f"ERROR: Missing manifest: {args.manifest}", file=sys.stderr)
        return 1

    try:
        df = pd.read_csv(args.manifest, keep_default_na=False)
        kept = df[df["keep_for_eval"] == True].reset_index(drop=True)  # noqa: E712

        tables_dir = args.outputs_dir / "tables"
        figures_dir = args.outputs_dir / "figures"
        tables_dir.mkdir(parents=True, exist_ok=True)
        figures_dir.mkdir(parents=True, exist_ok=True)

        seg_rows: list[dict[str, Any]] = []
        example_candidates: dict[str, list[dict[str, Any]]] = {
            "normal": [],
            "benign": [],
            "malignant": [],
            "breast": [],
        }

        for _, row in tqdm(kept.iterrows(), total=len(kept), desc="Stage 3 segment", unit="scan"):
            scan_id = str(row["scan_id"])
            dataset = str(row["dataset"])
            orig_class = str(row["orig_class"])
            is_normal = bool(row["is_normal"])
            raw_npz = Path(str(row["npz_path"]))
            rest_npz = args.restored_dir / f"{scan_id}.npz"
            if not rest_npz.exists():
                raise FileNotFoundError(f"Missing Stage 2 restored shard: {rest_npz}")

            with np.load(raw_npz) as d0, np.load(rest_npz) as d1:
                raw_u8 = d0["img_raw_u8"]
                gt_mask_raw = d0["gt_mask_u8"]
                despeckled_u8 = d1["img_despeckled_u8"]
                final_u8 = d1["img_final_u8"]
                clahe_first_u8 = d1["img_inv_clahe_first_u8"]

            # GT ROI track (Normal uses fixed central 50%x50% ROI per Algorithm 2)
            if is_normal:
                bbox_gt = NORMAL_ROI_XYWH
                m_roi_gt = binary_rect_mask(IMG_SIZE, bbox_gt)
            else:
                m_roi_gt = (gt_mask_raw > 0).astype(np.uint8)
                bbox_gt = compute_tight_bbox(m_roi_gt)
            guard_gt = compute_guard_bbox(bbox_gt, margin=args.guard_margin, size=IMG_SIZE)
            m_nroi_gt = (1 - binary_rect_mask(IMG_SIZE, guard_gt)).astype(np.uint8)

            # Auto-Watershed ROI track (unsupervised)
            m_roi_auto, m_nroi_auto, bbox_auto, guard_auto, fallback_used = segment_watershed_roi(
                img_final_u8=final_u8,
                img_raw_u8=raw_u8,
                is_normal=is_normal,
                block_size=args.block_size,
                adaptive_c=args.adaptive_c,
                guard_margin=args.guard_margin,
            )

            dice, iou = compute_dice_iou(m_roi_auto, m_roi_gt)

            # Export unified handoff bundle matching docs/project-workload-handoff-specification.md
            ds_bundle_dir = args.bundles_dir / dataset
            ds_bundle_dir.mkdir(parents=True, exist_ok=True)
            bundle_path = ds_bundle_dir / f"{scan_id}.npz"
            np.savez_compressed(
                bundle_path,
                img_raw=(raw_u8.astype(np.float32) / 255.0),
                img_despeckled=(despeckled_u8.astype(np.float32) / 255.0),
                img_despeckle_first=(final_u8.astype(np.float32) / 255.0),
                img_clahe_first=(clahe_first_u8.astype(np.float32) / 255.0),
                m_roi_auto=m_roi_auto.astype(np.uint8),
                m_roi_gt=m_roi_gt.astype(np.uint8),
                m_nroi_auto=m_nroi_auto.astype(np.uint8),
                m_nroi_gt=m_nroi_gt.astype(np.uint8),
                bbox_auto=np.array(bbox_auto, dtype=np.int32),
                bbox_gt=np.array(bbox_gt, dtype=np.int32),
                guard_auto=np.array(guard_auto, dtype=np.int32),
                guard_gt=np.array(guard_gt, dtype=np.int32),
            )

            auto_bbox_frac = float((bbox_auto[2] * bbox_auto[3]) / (IMG_SIZE * IMG_SIZE))
            gt_bbox_frac = float((bbox_gt[2] * bbox_gt[3]) / (IMG_SIZE * IMG_SIZE))
            auto_nroi_frac = float(m_nroi_auto.mean())
            gt_nroi_frac = float(m_nroi_gt.mean())

            seg_rows.append(
                {
                    "scan_id": scan_id,
                    "dataset": dataset,
                    "orig_class": orig_class,
                    "is_normal": is_normal,
                    "fold": int(row["fold"]),
                    "bundle_path": bundle_path.as_posix(),
                    "dice": round(dice, 6),
                    "iou": round(iou, 6),
                    "fallback_used": fallback_used,
                    "auto_bbox_x": bbox_auto[0],
                    "auto_bbox_y": bbox_auto[1],
                    "auto_bbox_w": bbox_auto[2],
                    "auto_bbox_h": bbox_auto[3],
                    "auto_guard_y": guard_auto[1],
                    "gt_guard_y": guard_gt[1],
                    "auto_bbox_area_frac": round(auto_bbox_frac, 6),
                    "gt_bbox_area_frac": round(gt_bbox_frac, 6),
                    "auto_nroi_area_frac": round(auto_nroi_frac, 6),
                    "gt_nroi_area_frac": round(gt_nroi_frac, 6),
                    "auto_top_collision": guard_auto[1] == 0,
                    "gt_top_collision": guard_gt[1] == 0,
                }
            )

            ex_rec = {
                "scan_id": scan_id,
                "is_normal": is_normal,
                "dice": dice,
                "img_final": final_u8.astype(np.float32) / 255.0,
                "m_roi_gt": m_roi_gt,
                "m_roi_auto": m_roi_auto,
                "guard_auto": guard_auto,
            }
            if is_normal:
                if len(example_candidates["normal"]) < 1:
                    ex_rec["label"] = "(a) BUSI Normal"
                    example_candidates["normal"].append(ex_rec)
            elif dataset == "BUSI" and orig_class == "benign":
                example_candidates["benign"].append(ex_rec)
            elif dataset == "BUSI" and orig_class == "malignant":
                example_candidates["malignant"].append(ex_rec)
            elif dataset == "BrEaST":
                example_candidates["breast"].append(ex_rec)

        seg_df = pd.DataFrame(seg_rows)
        seg_csv = tables_dir / "exp2_seg_dice.csv"
        seg_df.to_csv(seg_csv, index=False)

        # Pick median-Dice representative lesions for honest visualization (no cherry-picking)
        examples: list[dict[str, Any]] = []
        if example_candidates["normal"]:
            examples.append(example_candidates["normal"][0])
        for key, lbl in [
            ("benign", "(b) BUSI Benign"),
            ("malignant", "(c) BUSI Malignant"),
            ("breast", "(d) BrEaST Lesion"),
        ]:
            cands = sorted(example_candidates[key], key=lambda x: x["dice"])
            if cands:
                pick = cands[len(cands) // 2]
                pick["label"] = lbl
                examples.append(pick)

        overlay_fig = figures_dir / "exp2_roi_guard_overlay.png"
        if not args.skip_plots:
            plot_exp2_roi_guard_overlay(examples, seg_df, overlay_fig)

        les_df = seg_df[~seg_df["is_normal"]]
        stats_by_ds: dict[str, Any] = {}
        for scope, sub in [
            ("BUSI_lesions", les_df[les_df["dataset"] == "BUSI"]),
            ("BrEaST_lesions", les_df[les_df["dataset"] == "BrEaST"]),
            ("ALL_lesions", les_df),
        ]:
            stats_by_ds[scope] = {
                "n": int(len(sub)),
                "dice_mean": round(float(sub["dice"].mean()), 4),
                "dice_median": round(float(sub["dice"].median()), 4),
                "dice_std": round(float(sub["dice"].std()), 4),
                "iou_mean": round(float(sub["iou"].mean()), 4),
                "iou_median": round(float(sub["iou"].median()), 4),
                "fallback_count": int(sub["fallback_used"].sum()),
                "auto_nroi_frac_median": round(float(sub["auto_nroi_area_frac"].median()), 4),
                "gt_nroi_frac_median": round(float(sub["gt_nroi_area_frac"].median()), 4),
                "auto_top_collisions": int(sub["auto_top_collision"].sum()),
                "gt_top_collisions": int(sub["gt_top_collision"].sum()),
            }

        summary = {
            "stage": "stage3_segment",
            "status": "ok",
            "exit_code": 0,
            "warnings": [],
            "error": None,
            "counts": {
                "bundles_written": len(seg_df),
                "normal_scans_fixed_roi": int(seg_df["is_normal"].sum()),
                "lesion_scans": int(len(les_df)),
                "params": {
                    "block_size": args.block_size,
                    "adaptive_c": args.adaptive_c,
                    "guard_margin": args.guard_margin,
                },
                "metrics": stats_by_ds,
            },
            "artifacts": {
                "bundles_dir": args.bundles_dir.as_posix(),
                "seg_dice_csv": seg_csv.as_posix(),
                "overlay_figure": overlay_fig.as_posix() if not args.skip_plots else None,
            },
        }
        summary_path = args.outputs_dir / "stage3_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        if args.json_summary:
            print(json.dumps(summary, indent=2))
        else:
            print("=== Stage 3 Segmentation & Handoff Bundles Complete ===")
            print(f"Bundles written: {len(seg_df)} -> {args.bundles_dir}")
            for k, v in stats_by_ds.items():
                print(
                    f"  {k:15s}: n={v['n']:3d}, Dice={v['dice_mean']:.4f} (med {v['dice_median']:.4f}), "
                    f"IoU={v['iou_mean']:.4f}, fallbacks={v['fallback_count']}, "
                    f"NROI_med={v['auto_nroi_frac_median']:.3f}, top_coll_auto={v['auto_top_collisions']}"
                )
            if not args.skip_plots:
                print(f"Figure saved: {overlay_fig}")
        return 0
    except Exception as exc:
        err_payload = {
            "stage": "stage3_segment",
            "status": "error",
            "exit_code": 1,
            "warnings": [],
            "error": str(exc),
            "counts": {},
        }
        if args.json_summary:
            print(json.dumps(err_payload, indent=2))
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
