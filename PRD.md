# Product Requirements Document (PRD) — BimbaKaaval

- **Product:** BimbaKaaval — ROI-Excluded Semi-Fragile DWT Watermarking & Speckle-Restored Breast Ultrasound CAD Pipeline
- **Version:** `0.1.0-scaffold` (BCSE403L Digital Image Processing, Winter 2026–2027, VIT Vellore)
- **Status:** Mayur's scope complete & verified — Stages 1–3 + Exp 4 Attack Suite (`15/15` unit tests passing); HariPrannav's scope (Stages 4–5 & `stats_eval.py`) not yet implemented.
- **Authors:** Mayur R Keni (24BCE0686), HariPrannav S (24BCE0659) — SCOPE, VIT Vellore

> **Disclaimer:** BimbaKaaval is an academic empirical research study on public benchmark datasets (BUSI, BrEaST). It is **not** a clinical diagnostic tool or medical device.

---

## 1. Problem Statement & Threat Model

B-mode breast ultrasound scans exchanged in cloud teleradiology and automated Computer-Aided Diagnosis (CAD) workflows face two coupled engineering problems that are rarely evaluated jointly:

1. **Multiplicative speckle noise** degrades lesion boundary contrast, weakening watershed segmentation, handcrafted radiomic texture features (GLCM, LBP), and deep CNN classification.
2. **Invisible watermarking distortion & tampering** during external transmission: conventional full-image frequency-domain watermarking perturbs tumor pixels and can drift CAD predictions, whereas fragile cryptographic hashes (SHA-256) break under routine lossy JPEG compression.

### Failure & Abuse Vectors Addressed
| Vector | Risk | Mitigation in BimbaKaaval |
|---|---|---|
| **Multiplicative speckle & inverted preprocessing order** | Applying non-linear CLAHE before homomorphic filtering breaks the logarithmic additive noise model and amplifies speckle. | Strict despeckle-first order: `ln → Wiener → Haar DWT BayesShrink → IDWT → exp → CLAHE`. |
| **DWT filter-tap bleed into ROI** | Embedding watermarks flush against the tumor contour lets 2-level Haar filter taps spill perturbations into diagnostic pixels. | Guarded bounding box `B_guard` padded by `m = 4 px` around tight ROI bounds; NROI excludes `B_guard`. |
| **Lossy teleradiology compression vs. malicious tampering** | SHA-256 falsely flags benign JPEG re-compression (QF 50–90) as tampering; unauthenticated exports permit copy-move splicing or lesion erasure. | `2×2` quadrant-wise 16-bit semi-fragile DCT pHash (64 bits total) embedded in NROI `LH2`/`HL2` sub-bands, plus optional exact SHA-256 lossless mode. |
| **Blind receiver ROI recovery failure** | Re-running watershed at the receiver causes segmentation drift and mismatched NROI extraction coordinates. | 64-bit ROI header `(x, y, w, h, PatientID)` repetition-coded in fixed top-border NROI coefficients of `LH2`/`HL2`. |
| **Dataset leakage & shape shortcut bias** | BUSI contains exact/near-duplicate scans (including conflicting cross-class labels), and fixed square ROIs on Normal scans leak class labels via geometry. | 64-bit pHash deduplication before stratified 5-fold CV; conflicting-label clusters dropped completely; geometry features restricted to 2-class tasks only. |
| **Unmeasured watermark-induced CAD drift** | Claiming "no significant difference" from a p-value alone does not prove clinical equivalence. | Paired 95% confidence intervals, Two One-Sided Tests (TOST at ±2% and ±3%), and McNemar's test. |

---

## 2. Target Personas & Jobs-to-be-Done

| Persona | Primary Needs | Solution |
|---|---|---|
| **Course Project Team / Researchers (VIT BCSE403L)** | Reproducible, CPU-runnable classical DIP + ML/DL pipeline aligned with Modules 1–7, producing statistically defensible Review II / IEEE-format tables and figures. | Staged Python CLI scripts (`src/stage1_ingest.py`–`stage5_watermark.py`), deterministic seeds, auditable `data/splits/manifest.csv`, automated Exp 1–4 outputs. |
| **Course Faculty / Peer Reviewers** | Clear traceability from pseudocode (Algorithms 1–4 in [Review 1 Report](docs/BimbaKaaval_BCSE403L_Review1_Report_Final.docx)) to code, leakage-free validation, and honest limitations. | Documented contracts in `Architecture.md`, explicit Auto-ROI vs GT-ROI tracks, exact raw vs post-dedup counts, and unmanipulated TOST/CI reporting. |
| **Teleradiology / CAD Security Student** | Practical demonstration showing benign JPEG compression passing verification while quadrant ROI splicing/erasure is flagged and localized. | Programmatic attack suite (JPEG QF 90/75/50, Gaussian noise σ = 0.01–0.03, quadrant copy-move/erasure) with visual localization outputs. |

---

## 3. Functional Requirements & Verification Matrix

| ID | Requirement | Implementation | Verified By |
|---|---|---|---|
| **FR-01** | Ingest BUSI (780 raw images, 798 masks) and BrEaST (256 raw cases, 522 PNGs) directly from `data/raw/*.zip` without mutating `data/raw/`. Handle mixed BUSI mask modes (`1`, `RGB`, `RGBA`), BUSI multi-mask union (17 cases), BrEaST `RGBA` alpha borders, and BrEaST mask RGB parsing (`case010_tumor.png` alpha=75). | `src/stage1_ingest.py` | Verified via `stage1_ingest.py` run + `tests/test_stage1_ingest.py` (`6/6` OK) |
| **FR-02** | Deduplicate BUSI via 64-bit DCT pHash (`T_dup = 4`, configurable) using union-find connected components; keep deterministic lowest-ID representative for same-class clusters and drop all members of cross-class colliding clusters. Generate stratified 5-fold CV splits and auditable `data/splits/manifest.csv`. | `src/stage1_ingest.py` | Verified: `619` kept (`332` benign, `193` malignant, `94` normal), `8` conflict clusters visually confirmed & dropped, `0` cross-fold `d ≤ 4` leaks (`6/6` OK) |
| **FR-03** | Join BrEaST clinical labels (`benign` vs `malignant`) from external TCIA spreadsheet when present in `data/raw/`; exclude the 4 normal scans (`case045`, `case061`, `case209`, `case213`) leaving 252 external 2-class test scans. | `src/stage1_ingest.py` | Verified: `BrEaST-Lesions-USG-clinical-data-Dec-15-2023.xlsx` joined (`154` benign, `98` malignant, `4` normal excluded) |
| **FR-04** | Implement despeckle-first homomorphic restoration (`ln → 5×5 Wiener → 2D Haar BayesShrink → IDWT → exp → CLAHE 8×8`), inverted order (`CLAHE → Despeckle`), and baselines (Raw, Lee, Frost, SRAD) evaluated via ENL, EPI, CNR, and synthetic-speckle PSNR/SSIM (Exp 1 & Exp 2). | `src/stage2_restore.py` | Verified via `stage2_restore.py` + `tests/test_stage2_restore.py` (`10/10` total OK); `871` restored `.npz` shards (`125 MB`), Exp 1/2 CSV tables & figures generated |
| **FR-05** | Segment lesion ROIs via adaptive Gaussian thresholding (`blockSize=35`), morphological open (`disk(3)`) & close (`disk(5)`), and distance-transform marker-controlled watershed. Assign `(64, 64, 128, 128)` to Normal scans. Build corner-clamped `m = 4 px` guard box `B_guard` and NROI mask outside `B_guard`. Track both Auto-ROI and GT-ROI. | `src/stage3_segment.py` | Verified via `stage3_segment.py` + `tests/test_stage3_segment.py` (`871` unified handoff bundles, `exp2_seg_dice.csv`, `exp2_roi_guard_overlay.png`); ALL lesion Dice `0.1437` (med `0.0000`), confirming why GT-ROI track is essential |
| **FR-06** | Extract GLCM (`d=[1,2]`, `0°/45°/90°/135°`) and rotation-invariant LBP (`P=16, R=2`). Restrict 3-class BUSI to texture-only features; add geometric descriptors only for 2-class Benign-vs-Malignant (BUSI & BrEaST). Train class-weighted XGBoost (with inside-fold SMOTE option) and a whole-image CPU CNN (4-block CNN / MobileNetV2). | `src/stage4_cad.py` *(planned)* | `(pending implementation & benchmark)` |
| **FR-07** | Implement 2-level 2D Haar DWT watermarking in both Full-Image and Guarded-NROI modes: repetition-coded 64-bit `(x, y, w, h, PatientID)` top-border header + 64-bit `2×2` quadrant DCT semi-fragile pHash in `LH2`/`HL2` (`C' = C + α · W`), blind receiver decoding & quadrant tamper localization, plus optional SHA-256 lossless mode. | `src/stage5_watermark.py` *(planned)* | `(pending implementation & benchmark)` |
| **FR-08** | Run attack & equivalence evaluation: JPEG QF 90/75/50, Gaussian noise (`σ = 0.01–0.03`), quadrant copy-move/lesion erasure, PSNR/SSIM/bpp/BER/NC/TPR/FPR, paired 95% CIs, TOST (±2%, ±3%), and McNemar's test (Exp 3 & Exp 4). | `src/attacks.py` *(verified)*; `src/stage5_watermark.py`, `src/eval_stats.py` *(planned)* | Attack engine verified (`16` attacks, in-memory JPEG, `tests/test_attacks.py` OK, `exp4_attack_grid.png`); verifier & TOST `(pending)` |

---

## 4. Non-Functional Requirements & Observed SLOs

| Category | Target / Constraint | Observed Value |
|---|---|---|
| **Compute Target** | CPU-only execution inside WSL2 (Linux) using `.venv` (Python `3.14.4`, `torch==2.16.0+cpu`, `xgboost-cpu==3.5.0`) | Environment verified; pipeline runtime `(pending benchmark)` |
| **Data Immutability** | Zero writes, renames, or deletions inside `data/raw/`; raw archives remain intact | Verified (zip inspection read-only) |
| **Reproducibility** | Deterministic random seed (`42`), pinned `requirements.txt`, full provenance in `data/splits/manifest.csv` | `requirements.txt` pinned; end-to-end determinism `(pending)` |
| **Image Standardization** | `256×256` 8-bit grayscale (`INTER_CUBIC` for images, `INTER_NEAREST` for binary masks) | Contract defined; execution `(pending)` |
| **Storage Footprint** | Compressed `.npz` per scan under `data/processed/` (gitignored) | `57 MB` raw (`1,036`) + `125 MB` restored (`871`) + `217 MB` unified bundles (`871`) = `~398 MB` |
| **Stage 1–5 End-to-End Runtime** | Practical CPU completion within a single lab session | `(pending benchmark)` |
| **Diagnostic Equivalence (Exp 3)** | Guarded-NROI DWT vs. Unwatermarked TOST within ±2% / ±3% margins | `(pending benchmark)` |
| **Watermarking Quality & Security (Exp 4)** | High imperceptibility (PSNR/SSIM), JPEG QF 50–90 tolerance, quadrant tamper detection | `(pending benchmark)` |

---

## 5. Out of Scope (Deferred to V2)

- Native full-resolution, multi-frame hospital DICOM cine loops and DICOM PS3.15 PKI integration.
- Deep-learning lesion segmentation (e.g., U-Net / nnU-Net) replacing classical watershed — deferred; GT-ROI upper-bound track covers the gap empirically.
- GPU-accelerated training or large multi-thousand-scan multi-center clinical trials.
- Interactive web dashboard / clinical PACS viewer frontend (current scope is reproducible CLI scripts and publication-ready Matplotlib outputs).
- Commercial/regulatory deployment (FDA/CE certification) — strictly academic empirical study.
