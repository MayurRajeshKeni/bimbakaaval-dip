# BimbaKaaval — 50/50 Workload Division & Handoff Specification

**Course:** BCSE403L — Digital Image Processing (Winter Semester 2026–2027)\
**Institution:** School of Computer Science and Engineering (SCOPE), VIT Vellore\
**Faculty Guide:** Dr. Anisha M. Lal\
**Repository:** <https://github.com/MayurRajeshKeni/bimbakaaval-dip>

---

## 1. Environment & Git Workflow

* **Python Version:** Python 3.12+ inside a local `.venv`
* **Install:** `pip install -r requirements.txt`\
  *(Note: `torch` and `torchvision` are pinned to Linux/Windows x86_64 `+cpu` wheels. If using macOS or an NVIDIA GPU with CUDA, swap out those two lines before installing.)*
* **Datasets (Local Only — Gitignored):** Place extracted `BUSI` and `BrEaST` datasets inside `data/raw/`. Never commit raw images, `.npz` bundles, `.zip` files, or `.venv/`.
* **Branching Strategy:**
  * Mayur: `mayur/dip-frontend`
  * HariPrannav: `hari/cad-watermark`
  * Open Pull Requests into `main` after each stage passes a 10-image sanity check.

---

## 2. Finalized 50/50 Workload Division

| Owner & Branch | Scope & BCSE403L Modules | Scripts & Deliverables | Algorithms & Experiments |
| :--- | :--- | :--- | :--- |
| **Mayur R Keni** (`24BCE0686`)<br>Branch: `mayur/dip-frontend` | **Stages 1–3 + Attack Suite**<br>Modules 1–5 & Exp 4 Attack Engine | • `src/stage1_ingest.py`: BUSI pHash near-duplicate filtering, BrEaST 252-lesion ingestion (4 normal scans excluded), `256 × 256` normalization, frozen `data/splits/manifest.csv` (5-fold CV + external test)<br>• `src/stage2_despeckle.py`: Despeckle-first Log-Wiener + 2D Haar DWT BayesShrink prior to `8 × 8` CLAHE, plus `--order clahe_first` toggle<br>• `src/baselines.py`: Lee, Frost, and SRAD filters; ENL, EPI, CNR (real scans) and PSNR/SSIM (synthetic speckle)<br>• `src/stage3_segment.py`: Gaussian adaptive thresholding (`blockSize=35`), morph open (`disk(3)`) / close (`disk(5)`), marker-controlled watershed, `50% × 50%` Normal ROI `(64, 64, 128, 128)`, `m = 4` px `B_guard` & `M_NROI`, `.npz` bundle export + Auto vs. GT Dice/IoU<br>• `src/attacks.py`: Programmatic telemedicine attacks — in-memory JPEG QF `90, 75, 50` round-trips, Gaussian noise (`σ = 0.01–0.03`), and `2 × 2` ROI quadrant copy-move splicing & lesion erasure + ground-truth tampered-quadrant flags + visual attack grids | **Algorithms 1 & 2**<br>**Exp 1** (Despeckling baselines)<br>**Exp 2** (Watershed Dice/IoU & order image sets)<br>**Exp 4** (Attack generation & attacked-scan visuals) |
| **HariPrannav S** (`24BCE0659`)<br>Branch: `hari/cad-watermark` | **Stages 4–5 + Statistical Equivalence**<br>Modules 6–7 & CAD/WM Evaluation | • `src/stage4_cad.py`: GLCM (`0°, 45°, 90°, 135°`) + rotation-invariant LBP (texture-only for 3-class BUSI; `+ shape` for 2-class BUSI/BrEaST), class-weighted XGBoost/SVM with inside-fold SMOTE, whole-image CNN baseline (MobileNetV2 / 4-block CNN), Auto-ROI vs. GT-ROI tracks<br>• `src/stage5_wm.py`: 2-level Haar DWT (Full-Image DWT baseline vs. Guarded-NROI DWT), 64-bit blind border header (`x, y, w, h` + Patient ID, repetition-coded), `2 × 2` quadrant DCT pHash (`4 × 16 = 64` bits) in `LH2`/`HL2`, optional lossless SHA-256 mode, blind receiver decoder & quadrant tamper map<br>• `src/stats_eval.py`: Runs Stage 5 verifier across `attacks.py` suite (watermarked PSNR/SSIM, capacity, BER/NC, TPR/FPR, `2 × 2` localization accuracy) and computes paired 95% CIs, TOST (`±2%`, `±3%`), and McNemar's test on CAD predictions | **Algorithms 3 & 4**<br>**Exp 2** (Order impact on CAD)<br>**Exp 3** (Full-Image vs. Guarded-NROI equivalence)<br>**Exp 4** (Verifier scoring & security tables) |
| **Joint (Both)** | **Integration, Review II & Paper** | • `run_pipeline.py` end-to-end CPU integration & live JPEG-vs-quadrant-tamper demo<br>• Consolidate Exp 1–4 tables, before/after panels, and ROC/confusion-matrix figures<br>• Review II / Final report, 6-page IEEE conference manuscript, and post-Review II VIT IPR cell check | Final consolidated results & paper |

---

## 3. Handoff Contract & Data Schema

### Dtype Conventions

* **Internal transforms & feature extraction (Stages 1–4):** `float32` in `[0.0, 1.0]`
* **Watermarking I/O & JPEG attack suite (Stage 5 & `attacks.py`):** `uint8` in `[0, 255]` (avoid rounding drift during JPEG round-trips)
* **Binary masks (`m_roi_*`, `m_nroi_*`):** `uint8` (`0` or `1`)

### Shared Artifacts

| Direction | Path & Format | Specification |
| :--- | :--- | :--- |
| **Mayur → Hari**<br>(Committed) | `data/splits/manifest.csv` | Columns: `scan_id, dataset, label, fold, is_normal, is_duplicate, x, y, w, h` (`fold = -1` for BrEaST external test set) |
| **Mayur → Hari**<br>(Local, gitignored) | `data/processed/{dataset}/{scan_id}.npz` | Keys: `img_raw`, `img_despeckle_first`, `img_clahe_first`, `m_roi_auto`, `m_roi_gt`, `m_nroi_auto`, `m_nroi_gt`, `bbox_auto`, `bbox_gt` |
| **Mayur → Hari**<br>(Committed) | `src/attacks.py` | Exposes `apply_attack_suite(img_wm, bbox, seed=42)` returning `{attack_name: (attacked_img, gt_tampered_quadrants_bool4)}`. Uses in-memory `cv2.imencode('.jpg', ...)` / `cv2.imdecode(...)` so no temp files touch disk. |
| **Mayur → Shared** | `outputs/exp1_despeckling.csv`<br>`outputs/exp2_seg_dice.csv` | Per-scan and mean ENL, EPI, CNR (real) + PSNR/SSIM (synthetic speckle) vs. Lee/Frost/SRAD; Auto-Watershed Dice & IoU vs. radiologist GT masks. |
| **Hari → Shared** | `outputs/exp2_order_cad.csv`<br>`outputs/exp3_equivalence.csv`<br>`outputs/exp4_security.csv` | Despeckle-first vs. CLAHE-first CAD metrics; 95% CIs, TOST (`±2%`, `±3%`), McNemar's test (CNN & XGBoost/SVM); BER/NC, TPR/FPR, `2 × 2` quadrant localization accuracy. |

---

## 4. Parallel Execution Tip

HariPrannav does not need to wait for Stages 1–3 to finish: mock 10 dummy `.npz` bundles matching the schema above to build and unit-test `stage4_cad.py`, `stage5_wm.py`, and `stats_eval.py` in parallel while Mayur finalizes `manifest.csv` and the real processed bundles.