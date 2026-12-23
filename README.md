# BimbaKaaval

*An Empirical Study of Full-Image vs. ROI-Excluded Semi-Fragile DWT Watermarking on Speckle-Restored Radiomic and CNN Breast Ultrasound Classifiers.*

---

## 1. Overview & Objective

BimbaKaaval is a BCSE403L Digital Image Processing (VIT Vellore, Winter 2026–2027) research pipeline evaluating a core question for ultrasound Computer-Aided Diagnosis (CAD) and teleradiology:

> **Does ROI-excluded, semi-fragile DWT watermarking preserve diagnostic accuracy across both radiomic ML and whole-image CNN classifiers while tolerating lossy JPEG compression and localizing ROI tampering?**

The pipeline runs CPU-only inside WSL2 using pinned open-source Python libraries (`OpenCV`, `scikit-image`, `PyWavelets`, `XGBoost`, `PyTorch CPU`) on two public breast ultrasound benchmarks:
- **BUSI** (`780` raw scans / `798` masks across Normal, Benign, Malignant) — pHash-deduplicated stratified 5-fold CV (3-class & 2-class).
- **BrEaST** (`256` raw scans: `252` lesion scans — `154` benign / `98` malignant + `4` excluded normal scans) — zero-shot 2-class external validation.

---

## 2. Core Engineering Highlights

| Challenge | Traditional Approach Flaw | Solution |
|---|---|---|
| **Speckle vs. Contrast Order** | Applying CLAHE before homomorphic filtering breaks the logarithmic additive noise model and amplifies speckle. | Despeckle-first order: `ln → 5×5 Wiener → 2D Haar BayesShrink → IDWT → exp → CLAHE (8×8)`, benchmarked vs. Lee, Frost, and SRAD. |
| **DWT Boundary Bleed** | Embedding watermarks flush against the tumor contour leaks 2-level Haar filter-tap distortion into ROI pixels. | Tight ROI bounding box padded with an `m = 4 px` guard margin (`B_guard`), matching 1 coefficient span in `LH2`/`HL2` (`64×64`). |
| **JPEG Fragility & Blind Recovery** | SHA-256 breaks on benign lossy JPEG teleradiology compression; re-running segmentation at the receiver causes ROI drift. | Repetition-coded 64-bit `(x, y, w, h, PatientID)` top-border header + `2×2` quadrant 16-bit semi-fragile DCT pHash (64 bits) in NROI `LH2`/`HL2`. |
| **Data Leakage & Shape Bias** | BUSI contains exact/near-duplicates (including conflicting cross-class labels), and fixed Normal ROIs leak shape labels. | 64-bit pHash union-find dedup (`T_dup = 4`, cross-class conflict clusters dropped); 3-class uses texture-only GLCM/LBP features. |
| **Claiming "No Degradation"** | Non-significant p-values alone do not prove equivalence. | Paired 95% confidence intervals, Two One-Sided Tests (TOST at `±2%`, `±3%`), and McNemar's test. |

---

## 3. End-to-End System Architecture

```mermaid
flowchart TD
    A["1. Raw Archives: BUSI & BrEaST (data/raw/*.zip)"] --> B["2. Stage 1: Ingest, RGBA/Mask Norm, pHash Dedup & 5-Fold CV"]
    B --> C["3. Stage 2: Despeckle-First Restore vs Lee/Frost/SRAD & Order Ablation"]
    C --> D["4. Stage 3: Adaptive Watershed + m=4 px Guarded B_guard Partitioning"]
    D --> E["5. Stage 5: Full-Image vs Guarded-NROI 2-Level Haar DWT Watermark"]
    E --> F["6. Attacks: JPEG QF 90/75/50, Gaussian Noise & Quadrant ROI Tamper"]
    D --> G["7. Stage 4: Radiomic XGBoost (Auto/GT-ROI) & Whole-Image CNN"]
    E --> G
    F --> H["8. Evaluation: ENL/EPI/CNR, PSNR/SSIM/BER/TPR, 95% CI, TOST & McNemar"]
    G --> H
```

1. **Ingest & Deduplicate:** Read zips read-only, normalize mixed mask modes/RGBA borders, union BUSI multi-masks, deduplicate via 64-bit pHash (`T_dup = 4`), emit `data/splits/manifest.csv` and `data/processed/<scan_id>.npz`.
2. **Restore & Ablate:** Apply `Log-Wiener + Haar BayesShrink → CLAHE` and benchmark against `CLAHE → Despeckle`, Raw, Lee, Frost, and SRAD (Exp 1 & Exp 2).
3. **Partition ROI/NROI:** Run adaptive Gaussian threshold + morphological open/close + marker-controlled watershed (or central `50%×50%` window for Normal) and pad corners by `m = 4 px`.
4. **Watermark & Attack:** Embed blind border header + `2×2` quadrant semi-fragile DCT pHash in NROI `LH2`/`HL2`; evaluate JPEG QF 90/75/50, Gaussian noise, and quadrant copy-move/erasure (Exp 4).
5. **Classify & Test Equivalence:** Train class-weighted XGBoost (texture-only for 3-class; texture+shape for 2-class) and whole-image CNN across unwatermarked vs. Full-Image DWT vs. Guarded-NROI DWT using 95% CIs, TOST, and McNemar's test (Exp 3).

---

## 4. Key Capabilities

- Read-only zip ingestion handling real-world quirks (17 BUSI multi-mask images, 2 RGBA BUSI masks, 163 tinted BrEaST RGBA images, `case010_tumor.png` alpha=75).
- Auditable duplicate detection with conflict-class exclusion (`benign (433)` == `malignant (145)` exact SHA-256 duplicate verified).
- Dual ROI tracks (**Auto-Watershed ROI** and **GT-ROI** upper bound) to isolate classical segmentation error from watermarking effects.
- Dual integrity verification modes: JPEG-tolerant `2×2` quadrant semi-fragile DCT pHash (default) and optional exact SHA-256 lossless archiving.
- Publication-ready Okabe-Ito colorblind-safe IEEE Matplotlib outputs (`outputs/figures/`).

---

## 5. Technology Stack

- **Runtime:** Python `3.14.4` (CPU-only, WSL2 Linux `.venv`)
- **Image Processing & Wavelets:** `opencv-python==5.1.0.95`, `scikit-image==0.26.0`, `PyWavelets==1.10.0`, `scipy==1.18.1`, `pillow==13.0.0`, `ImageHash==5.0.3`
- **Data & ML/DL:** `numpy==2.5.5`, `pandas==3.1.2`, `scikit-learn==1.10.0`, `imbalanced-learn==0.14.2`, `xgboost-cpu==3.5.0`, `torch==2.16.0+cpu`, `torchvision==0.29.2+cpu`
- **Visualization & Docs:** `matplotlib==3.11.2`, `openpyxl==3.1.5`, `python-docx==1.2.0`, `pypdf==7.4.2`, `tqdm==4.70.2`

---

## 6. Directory Structure

```text
bimbakaaval-dip/
├── README.md                  # Public project showcase
├── PRD.md                     # Product requirements & verification matrix
├── Architecture.md            # System design, Mermaid diagrams & .npz/manifest contracts
├── Design.md                  # Publication figure visual tokens (CLI-only, no web UI)
├── RUNBOOK.md                 # Setup, OS-split commands & troubleshooting
├── Phases.md                  # Phased implementation roadmap & checklist
├── Rules.md                   # Coding, library, architecture & AI constraints
├── Memory.md                  # Persistent AI session state tracker
├── DEVLOG.md                  # Chronological engineering log & viva Q&As
├── UPDATE_PROMPT.md           # Reusable session wrap-up prompt template
├── requirements.txt           # Pinned CPU-only dependencies
├── .gitignore                 # Excludes .venv, raw zips, .npz, checkpoints, Zone.Identifier
├── docs/
│   ├── BimbaKaaval_BCSE403L_Review1_Report_Final.docx
│   └── Paper_on_datasetofbreastultrasoundimages.pdf
├── data/
│   ├── raw/                   # Read-only source zip archives & BrEaST xlsx (gitignored)
│   ├── processed/             # Raw (57 MB), restored (125 MB) & unified bundles (217 MB, gitignored)
│   └── splits/
│       └── manifest.csv       # 1,036-row auditable split & dedup manifest
├── src/
│   ├── stage1_ingest.py       # Implemented (BUSI/BrEaST ingest, dedup, 5-fold CV)
│   ├── stage2_restore.py      # Implemented (Log-Wiener+Haar, CLAHE, Lee/Frost/SRAD)
│   ├── stage3_segment.py      # Implemented (Watershed, B_guard m=4 px, handoff bundles)
│   └── attacks.py             # Implemented (16-attack in-memory JPEG/noise/tamper suite)
├── tests/
│   ├── test_stage1_ingest.py  # 6/6 contract & anti-leakage tests
│   ├── test_stage2_restore.py # 4/4 filter stability & artifact tests
│   ├── test_stage3_segment.py # 3/3 bundle dtype & guard-clamp tests
│   └── test_attacks.py        # 2/2 attack determinism & quadrant isolation tests
└── outputs/
    ├── stage1_summary.json    # Structured Stage 1 run summary
    ├── stage2_summary.json    # Structured Stage 2 run summary
    ├── stage3_summary.json    # Structured Stage 3 run summary
    ├── attacks_smoke_summary.json
    ├── tables/                # exp1_*.csv + exp2_seg_dice.csv
    └── figures/
        ├── stage1_dedup_audit.png
        ├── stage1_conflict_samples.png
        ├── exp1_despeckle_grid.png
        ├── exp2_order_ablation.png
        ├── exp2_roi_guard_overlay.png
        └── exp4_attack_grid.png
```

---

## 7. Quick Start

> **Academic Research Disclaimer:** Evaluated strictly on public research datasets (BUSI, BrEaST). Not a clinical medical device; do not store patient-identifiable data or expose raw archives publicly.

**Verified Status Snapshot (2026-12-23):**
- **Mayur's full scope COMPLETE — Stages 1–3 + Exp 4 Attack Suite (`15/15` tests passing in `2.460s`):**
  - **Stage 1 (`src/stage1_ingest.py`):** `1,036` raw `.npz` (`57 MB`) + `data/splits/manifest.csv`. BUSI `780 → 619` (`332B / 193M / 94N`; `8` conflict clusters dropped at `T_dup=4`; `0` cross-fold leaks). BrEaST `256 → 252` (`154B / 98M`; `4` normals excluded; `0` cross-dataset hits).
  - **Stage 2 (`src/stage2_restore.py`):** `871` restored `.npz` (`125 MB`) + Exp 1/2 CSVs & figures. Pure `Log-Wiener+Haar`: ENL `293.65` vs Raw `60.17`, EPI `0.5644` vs Frost `0.1426`, CNR `1.0095` vs Raw `0.9146`, synth `L=8` PSNR `25.00 dB` / SSIM `0.6788`. `D→C` beats `C→D` in synth SSIM at `L=4, 8, 16`.
  - **Stage 3 (`src/stage3_segment.py`):** `871` unified handoff bundles (`217 MB`, `data/processed/bundles/{BUSI,BrEaST}/<scan_id>.npz`) + `outputs/tables/exp2_seg_dice.csv` + `exp2_roi_guard_overlay.png`. Classical `blockSize=35` watershed Dice: BUSI `0.1361` (med `0.0005`), BrEaST `0.1594` (med `0.0000`), ALL `0.1437` (`0` fallbacks, median NROI `0.939` Auto / `0.895` GT) — empirically motivating the GT-ROI track.
  - **Attack Suite (`src/attacks.py`):** `apply_attack_suite(img_wm, bbox, seed=42)` verified across `16` deterministic attacks (in-memory JPEG QF 90/75/50, Gauss σ `0.01–0.03`, single & multi-quadrant copy-move/erase) + `exp4_attack_grid.png`.
- **HariPrannav's scope (Stages 4–5 & `stats_eval.py`):** `(pending benchmark)`.

See [RUNBOOK.md](./RUNBOOK.md) for full Windows (PowerShell) and Linux/macOS/WSL2 setup, health checks, and troubleshooting.
