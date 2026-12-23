# Design Specifications — BimbaKaaval

> **CLI / Pipeline-Only Project:** BimbaKaaval currently has **no web UI, dashboard, or frontend sub-application**. All execution happens via Python CLI scripts inside `.venv`. This document defines the visual standards for **generated publication figures** (`outputs/figures/`) and **CLI/report outputs** so plots remain consistent, readable, and colorblind-safe for BCSE403L Review II and IEEE conference submission.

---

## 1. Aesthetic Theme

- **Style:** Clean, high-contrast academic IEEE-publication aesthetic (`matplotlib` white background, crisp spines, minimal gridlines, print-safe grayscale legibility).
- **Guiding Principles:**
  - Colorblind-safe palette distinguishing Raw, Baseline Despecklers, Despeckle-First, Unwatermarked, Full-Image DWT, and Guarded-NROI DWT consistently across all figures.
  - Zero fabricated mock charts or placeholder metrics; every plotted figure is generated directly from saved CSV/JSON experiment artifacts.
  - Consistent panel labels (`(a)`, `(b)`, `(c)`, `(d)`) and explicit units (dB, bits, bpp, px, %).

---

## 2. Color Palette

Colorblind-safe Okabe-Ito-inspired palette for all `outputs/figures/` plots:

| Semantic Role | Hex Token | Usage |
|---|---|---|
| Primary — Guarded-NROI DWT / Despeckle-First | `#0072B2` | Proposed method curves, bars, TOST intervals |
| Alert / Tamper — Full-Image DWT / Tampered Quadrant | `#D55E00` | Full-image watermark drift, tampered `2×2` quadrant overlay |
| Baseline — Unwatermarked Reference | `#009E73` | Reference accuracy / authentic quadrant highlight |
| Warning — Inverted Order (`CLAHE → Despeckle`) | `#E69F00` | Order-ablation comparison bars/lines |
| Neutral Baseline — Raw / Lee / Frost / SRAD | `#6B7280` | Classical filter baselines & reference lines |
| Secondary Accent — GT-ROI Upper Bound | `#CC79A7` | GT-ROI vs Auto-Watershed ROI comparisons |
| Canvas / Background | `#FFFFFF` | IEEE figure canvas background |
| Primary Ink / Axes / Text | `#111827` | Axis ticks, labels, titles, grid borders |
| Subtle Grid | `#E5E7EB` | Light dashed horizontal/vertical reference grids |

---

## 3. Typography

- **Figure Font Family:** `DejaVu Sans` (bundled with `matplotlib==3.11.2`, deterministic across WSL2/Linux and Windows).
- **Hierarchy:**
  - Panel title: `10–11 pt`, semibold/bold
  - Axis labels: `9–10 pt`, regular
  - Tick labels & legends: `8–9 pt`, regular
  - Annotations (e.g., TOST margin `±2%` / `±3%`): `7.5–8 pt`
- **Resolution:** `300 DPI` PNG (plus optional vector PDF) sized to IEEE single-column (`3.5 in` wide) or double-column (`7.16 in` wide).

---

## 4. Layout & Views

No web routes exist. Static figure & CLI output views map 1:1 to real pipeline stages:

| Output View | File Pattern | Status | Producer | Real Data Displayed |
|---|---|---|---|---|
| Stage 1 Dedup & Split Audit | `outputs/figures/stage1_dedup_audit.png` | Implemented | `stage1_ingest.py` | Raw vs retained counts, `T_dup` sensitivity, 5-fold class distribution, bbox coverage |
| Stage 1 Conflict Spot-Check | `outputs/figures/stage1_conflict_samples.png` | Implemented | `stage1_ingest.py` | Visual grid of all 8 dropped BUSI cross-class pHash conflict clusters (18 scans) |
| Exp 1 Despeckling Comparison | `outputs/figures/exp1_despeckle_grid.png` | Implemented | `stage2_restore.py` | Raw vs Lee vs Frost vs SRAD vs Log-Wiener+Haar vs D→C + ENL/EPI/PSNR bars |
| Exp 2 Order Ablation | `outputs/figures/exp2_order_ablation.png` | Implemented | `stage2_restore.py` | Raw vs D→C vs C→D + `|D→C − C→D|` diff map + paired ENL/CNR boxplots |
| Exp 2 Watershed Overlay | `outputs/figures/exp2_roi_guard_overlay.png` | Implemented | `stage3_segment.py` | Normal/Benign/Malignant/BrEaST GT vs Auto-Watershed contour + `B_guard` + Dice & NROI histograms |
| Exp 4 Attack Suite Grid | `outputs/figures/exp4_attack_grid.png` | Implemented | `attacks.py` | Clean, JPEG QF90/50, Gauss σ=0.02, Copy-Move Q1/Q4, Erase Q2, Combo Q1+Q4 with GT quadrant flags |
| Exp 3 Equivalence (TOST / CI) | `outputs/figures/exp3_tost_equivalence.png` | Planned | `eval_stats.py` | Paired Δ accuracy/F1 with 95% CIs against `±2%` and `±3%` equivalence bands |
| Exp 4 Tamper Verifier Demo | `outputs/figures/exp4_tamper_localization.png` | Planned | `stage5_watermark.py` | Receiver blind-decoded `2×2` quadrant pass/fail localization map |
