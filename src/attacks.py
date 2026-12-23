"""Programmatic telemedicine attack & tamper suite for BimbaKaaval (Exp 4).

Matches the handoff contract in ``docs/project-workload-handoff-specification.md``:
- Exposes ``apply_attack_suite(img_wm, bbox, seed=42)`` returning:
    ``{attack_name: (attacked_img_u8, gt_tampered_quadrants_bool4)}``
  where ``gt_tampered_quadrants_bool4`` is a boolean array of shape ``(4,)``
  ordered row-major ``[Q1=TL, Q2=TR, Q3=BL, Q4=BR]`` matching Algorithm 4.
- Uses strictly in-memory JPEG round-trips (``cv2.imencode`` / ``cv2.imdecode``)
  so zero temporary image files touch disk.
- Operates on ``uint8`` images in ``[0, 255]`` to prevent rounding drift.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLOR_ALERT = "#D55E00"
COLOR_BASE = "#009E73"


def jpeg_roundtrip_in_memory(img_u8: np.ndarray, quality: int) -> np.ndarray:
    """Lossy JPEG compression & decompression strictly in memory."""
    ok, buf = cv2.imencode(".jpg", img_u8, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError(f"cv2.imencode JPEG failed for quality={quality}")
    decoded = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    if decoded is None or decoded.shape != img_u8.shape:
        raise RuntimeError(f"cv2.imdecode JPEG failed or changed shape for quality={quality}")
    return decoded.astype(np.uint8)


def add_gaussian_noise_u8(
    img_u8: np.ndarray, sigma_01: float, rng: np.random.Generator
) -> np.ndarray:
    """Add zero-mean Gaussian noise defined on [0, 1] scale and return uint8."""
    img_f = img_u8.astype(np.float64) / 255.0
    noisy = np.clip(img_f + rng.normal(0.0, sigma_01, size=img_f.shape), 0.0, 1.0)
    return np.clip(np.rint(noisy * 255.0), 0, 255).astype(np.uint8)


def get_quadrant_slices(
    bbox_xywh: tuple[int, int, int, int], img_shape: tuple[int, int]
) -> list[tuple[int, int, int, int]]:
    """Split ROI bbox (x, y, w, h) into 4 row-major (x1, y1, x2, y2) quadrants."""
    h_img, w_img = img_shape
    x, y, w, h = (int(bbox_xywh[0]), int(bbox_xywh[1]), int(bbox_xywh[2]), int(bbox_xywh[3]))
    x1 = max(0, min(w_img - 2, x))
    y1 = max(0, min(h_img - 2, y))
    x2 = max(x1 + 2, min(w_img, x + w))
    y2 = max(y1 + 2, min(h_img, y + h))
    xm = (x1 + x2) // 2
    ym = (y1 + y2) // 2
    return [
        (x1, y1, xm, ym),  # Q1: Top-Left
        (xm, y1, x2, ym),  # Q2: Top-Right
        (x1, ym, xm, y2),  # Q3: Bottom-Left
        (xm, ym, x2, y2),  # Q4: Bottom-Right
    ]


def _extract_donor_patch(
    img_u8: np.ndarray,
    bbox_xywh: tuple[int, int, int, int],
    target_h: int,
    target_w: int,
    guard_margin: int = 4,
) -> np.ndarray:
    """Extract a donor texture patch from outside B_guard (resized if needed)."""
    h_img, w_img = img_u8.shape
    x, y, w, h = (int(v) for v in bbox_xywh)
    gx1 = max(0, x - guard_margin)
    gy1 = max(0, y - guard_margin)
    gx2 = min(w_img, x + w + guard_margin)
    gy2 = min(h_img, y + h + guard_margin)

    # Try largest contiguous rectangular strip outside B_guard
    candidates = [
        img_u8[0:gy1, :],
        img_u8[gy2:h_img, :],
        img_u8[:, 0:gx1],
        img_u8[:, gx2:w_img],
    ]
    valid = [c for c in candidates if c.shape[0] >= 4 and c.shape[1] >= 4]
    if valid:
        strip = max(valid, key=lambda arr: arr.size)
        return cv2.resize(strip, (target_w, target_h), interpolation=cv2.INTER_LINEAR).astype(np.uint8)
    # Last-resort fallback: corner patch
    corner = img_u8[0 : max(4, min(32, h_img)), 0 : max(4, min(32, w_img))]
    return cv2.resize(corner, (target_w, target_h), interpolation=cv2.INTER_LINEAR).astype(np.uint8)


def _apply_copymove_quadrant(
    img_u8: np.ndarray, bbox_xywh: tuple[int, int, int, int], q_idx: int
) -> np.ndarray:
    """Splice an outside-guard donor tissue patch over quadrant q_idx."""
    out = img_u8.copy()
    x1, y1, x2, y2 = get_quadrant_slices(bbox_xywh, img_u8.shape)[q_idx]
    th, tw = y2 - y1, x2 - x1
    donor = _extract_donor_patch(img_u8, bbox_xywh, target_h=th, target_w=tw)
    # Ensure visible intensity difference so copy-move is a genuine tamper
    if float(np.mean(np.abs(donor.astype(np.float32) - out[y1:y2, x1:x2].astype(np.float32)))) < 10.0:
        donor = np.clip(donor.astype(np.int16) + 55, 0, 255).astype(np.uint8)
    out[y1:y2, x1:x2] = donor
    return out


def _apply_erase_quadrant(
    img_u8: np.ndarray,
    bbox_xywh: tuple[int, int, int, int],
    q_idx: int,
    rng: np.random.Generator,
    guard_margin: int = 4,
) -> np.ndarray:
    """Erase lesion tissue in quadrant q_idx using smoothed background mean + mild texture."""
    out = img_u8.copy()
    h_img, w_img = img_u8.shape
    x, y, w, h = (int(v) for v in bbox_xywh)
    gx1 = max(0, x - guard_margin)
    gy1 = max(0, y - guard_margin)
    gx2 = min(w_img, x + w + guard_margin)
    gy2 = min(h_img, y + h + guard_margin)
    bg_mask = np.ones((h_img, w_img), dtype=bool)
    bg_mask[gy1:gy2, gx1:gx2] = False
    bg_vals = img_u8[bg_mask]
    fill_mean = float(np.mean(bg_vals)) if bg_vals.size > 0 else 128.0

    x1, y1, x2, y2 = get_quadrant_slices(bbox_xywh, img_u8.shape)[q_idx]
    patch = fill_mean + rng.normal(0.0, 4.0, size=(y2 - y1, x2 - x1))
    out[y1:y2, x1:x2] = np.clip(np.rint(patch), 0, 255).astype(np.uint8)
    return out


def apply_attack_suite(
    img_wm: np.ndarray,
    bbox: tuple[int, int, int, int] | np.ndarray,
    seed: int = 42,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Run the full Exp 4 telemedicine attack & quadrant tamper suite.

    Parameters
    ----------
    img_wm:
        Watermarked 2D uint8 grayscale image in ``[0, 255]``.
    bbox:
        Unpadded ROI bounding box ``(x, y, w, h)``.
    seed:
        Random seed for reproducible Gaussian noise and erasure texture.

    Returns
    -------
    dict[str, tuple[np.ndarray, np.ndarray]]
        Maps ``attack_name -> (attacked_img_u8, gt_tampered_quadrants_bool4)``.
    """
    if img_wm.ndim != 2 or img_wm.dtype != np.uint8:
        raise ValueError(f"Expected 2D uint8 img_wm, got shape={img_wm.shape}, dtype={img_wm.dtype}")
    bbox_t = (int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]))
    if bbox_t[2] <= 0 or bbox_t[3] <= 0:
        raise ValueError(f"Invalid ROI bbox for attack suite: {bbox_t}")

    rng = np.random.default_rng(seed)
    benign_flags = np.array([False, False, False, False], dtype=bool)
    suite: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    # 0. Clean (no attack)
    suite["clean"] = (img_wm.copy(), benign_flags.copy())

    # 1. Benign lossy JPEG compression (QF 90, 75, 50) — strictly in-memory
    for qf in (90, 75, 50):
        suite[f"jpeg_qf{qf}"] = (jpeg_roundtrip_in_memory(img_wm, quality=qf), benign_flags.copy())

    # 2. Additive Gaussian noise (sigma = 0.01, 0.02, 0.03 on [0, 1])
    for sigma in (0.01, 0.02, 0.03):
        suite[f"gauss_sigma_{sigma:.2f}"] = (
            add_gaussian_noise_u8(img_wm, sigma_01=sigma, rng=rng),
            benign_flags.copy(),
        )

    # 3. Single-quadrant copy-move splicing (Q1..Q4)
    for q_idx in range(4):
        flags = np.zeros(4, dtype=bool)
        flags[q_idx] = True
        suite[f"copymove_q{q_idx + 1}"] = (_apply_copymove_quadrant(img_wm, bbox_t, q_idx), flags)

    # 4. Single-quadrant lesion erasure (Q1..Q4)
    for q_idx in range(4):
        flags = np.zeros(4, dtype=bool)
        flags[q_idx] = True
        suite[f"erase_q{q_idx + 1}"] = (_apply_erase_quadrant(img_wm, bbox_t, q_idx, rng), flags)

    # 5. Multi-quadrant diagonal tamper (Q1 + Q4)
    multi = _apply_copymove_quadrant(img_wm, bbox_t, 0)
    multi = _apply_erase_quadrant(multi, bbox_t, 3, rng)
    suite["combo_cm_q1_erase_q4"] = (multi, np.array([True, False, False, True], dtype=bool))

    return suite


def plot_attack_grid(
    suite: dict[str, tuple[np.ndarray, np.ndarray]],
    bbox: tuple[int, int, int, int],
    scan_id: str,
    out_path: Path,
) -> None:
    """Visualize representative benign and tamper attacks with GT quadrant boxes."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans"})

    show_keys = [
        ("clean", "Clean"),
        ("jpeg_qf90", "JPEG QF90\n(benign)"),
        ("jpeg_qf50", "JPEG QF50\n(benign)"),
        ("gauss_sigma_0.02", "Gauss σ=0.02\n(benign)"),
        ("copymove_q1", "Copy-Move Q1\n(tamper)"),
        ("copymove_q4", "Copy-Move Q4\n(tamper)"),
        ("erase_q2", "Erase Q2\n(tamper)"),
        ("combo_cm_q1_erase_q4", "CM Q1 + Erase Q4\n(multi-tamper)"),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(7.16, 3.85), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    quads = get_quadrant_slices(bbox, suite["clean"][0].shape)

    for ax, (key, title) in zip(axes.flat, show_keys):
        img, flags = suite[key]
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        for q_idx, (x1, y1, x2, y2) in enumerate(quads):
            edge = COLOR_ALERT if flags[q_idx] else COLOR_BASE
            lw = 1.3 if flags[q_idx] else 0.7
            ls = "-" if flags[q_idx] else ":"
            ax.add_patch(
                patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=lw, edgecolor=edge, facecolor="none", linestyle=ls)
            )
        ax.set_title(title, fontsize=7.6, fontweight="bold", color=(COLOR_ALERT if flags.any() else "#111827"))
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(f"Exp 4 Telemedicine Attack & Quadrant Tamper Suite ({scan_id})", fontsize=9.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke-test and visualize Exp 4 attack suite.")
    parser.add_argument("--manifest", type=Path, default=Path("data/splits/manifest.csv"))
    parser.add_argument("--bundles-dir", type=Path, default=Path("data/processed/bundles"))
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json-summary", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        df = pd.read_csv(args.manifest, keep_default_na=False)
        kept = df[(df["keep_for_eval"] == True) & (df["dataset"] == "BUSI") & (df["orig_class"] == "malignant")].copy()  # noqa: E712
        kept["gt_bbox_area_frac"] = pd.to_numeric(kept["gt_bbox_area_frac"], errors="coerce")
        # Pick a clear mid-sized lesion for crisp visual demonstration
        mid = kept[(kept["gt_bbox_area_frac"] >= 0.15) & (kept["gt_bbox_area_frac"] <= 0.35)].iloc[0]
        scan_id = str(mid["scan_id"])
        bundle_path = args.bundles_dir / "BUSI" / f"{scan_id}.npz"
        if not bundle_path.exists():
            raise FileNotFoundError(f"Missing bundle {bundle_path}; run src/stage3_segment.py first")

        with np.load(bundle_path) as data:
            img_u8 = np.clip(np.rint(data["img_despeckle_first"] * 255.0), 0, 255).astype(np.uint8)
            bbox_gt = tuple(int(v) for v in data["bbox_gt"])

        suite = apply_attack_suite(img_u8, bbox_gt, seed=args.seed)
        fig_path = args.outputs_dir / "figures" / "exp4_attack_grid.png"
        plot_attack_grid(suite, bbox_gt, scan_id, fig_path)

        attack_stats = {}
        ref = suite["clean"][0].astype(np.float64)
        for name, (arr, flags) in suite.items():
            mse = float(np.mean((ref - arr.astype(np.float64)) ** 2))
            psnr = float("inf") if mse <= 1e-12 else float(10.0 * np.log10((255.0 * 255.0) / mse))
            attack_stats[name] = {
                "gt_tampered_quadrants": [bool(f) for f in flags],
                "psnr_vs_clean": None if not np.isfinite(psnr) else round(psnr, 3),
            }

        summary = {
            "stage": "attacks_smoke",
            "status": "ok",
            "exit_code": 0,
            "warnings": [],
            "error": None,
            "counts": {
                "demo_scan_id": scan_id,
                "n_attacks": len(suite),
                "attacks": attack_stats,
            },
            "artifacts": {"attack_grid_figure": fig_path.as_posix()},
        }
        out_json = args.outputs_dir / "attacks_smoke_summary.json"
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        if args.json_summary:
            print(json.dumps(summary, indent=2))
        else:
            print(f"=== Exp 4 Attack Suite Smoke Test ({scan_id}) ===")
            print(f"Generated {len(suite)} attacks in-memory -> {fig_path}")
            for k, v in attack_stats.items():
                p_str = "inf" if v["psnr_vs_clean"] is None else f"{v['psnr_vs_clean']:.2f} dB"
                print(f"  {k:22s}: tamper={v['gt_tampered_quadrants']}, PSNR={p_str}")
        return 0
    except Exception as exc:
        err = {"stage": "attacks_smoke", "status": "error", "exit_code": 1, "warnings": [], "error": str(exc), "counts": {}}
        if args.json_summary:
            print(json.dumps(err, indent=2))
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
