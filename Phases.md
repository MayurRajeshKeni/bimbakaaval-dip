# BimbaKaaval — Phased Implementation Roadmap

## Phase 1: Environment, Audit & Documentation Foundation
**Goal:** Lock down CPU-only WSL2 environment, audit raw datasets & Review 1 report, define schemas, and establish project documentation.
* [x] Create `.venv` and pin CPU-only dependencies in `requirements.txt` (commit `129520a`)
* [x] Audit `docs/BimbaKaaval_BCSE403L_Review1_Report_Final.docx` (Sections 3.1–3.5, Algorithms 1–4)
* [x] Read-only inspect `kaggle_BUSI_dataset.zip` (780 images, 798 masks, 17 multi-masks, mixed mask modes, SHA-256 & pHash dup counts)
* [x] Read-only inspect `BrEaST-Lesions_USG-images_and_masks-Dec-15-2023.zip` (256 cases, 252 `_tumor`, 14 `_other*`, 4 maskless normals, RGBA/alpha=75 quirk)
* [x] Evaluate BUSI pHash dedup sensitivity (`T_dup = 0, 2, 4, 6`) and lock policy (`T_dup = 4`, drop cross-class conflict clusters, union multi-masks)
* [x] Set up Prahari-style documentation (`PRD.md`, `Architecture.md`, `Design.md`, `RUNBOOK.md`, `README.md`, `Phases.md`, `Rules.md`, `Memory.md`, `DEVLOG.md`, `UPDATE_PROMPT.md`)
* [x] Download `BrEaST-Lesions-USG-clinical-data-Dec-15-2023.xlsx` from TCIA into `data/raw/` (verified 256 rows: 154 benign / 98 malignant / 4 normal)

## Phase 2: Stage 1 — Ingestion, Deduplication & Stratified 5-Fold Split
**Goal:** Stream raw zips read-only into standardized `256×256` `.npz` archives and emit an auditable `data/splits/manifest.csv`.
* [x] Implement `src/stage1_ingest.py` (read-only zip streaming, RGBA-on-black compositing, RGB mask binarization, BUSI multi-mask union, `INTER_CUBIC` image / `INTER_NEAREST` mask resize)
* [x] Implement 64-bit pHash union-find dedup (`--t-dup 4`), deterministic lowest-ID representative for same-class clusters, full drop for cross-class conflicts
* [x] Auto-join BrEaST labels from clinical `.xlsx` and exclude the 4 maskless normal scans (`case045`, `case061`, `case209`, `case213`)
* [x] Generate stratified 5-fold CV assignments (`seed=42`) for retained BUSI scans and write `data/splits/manifest.csv` (`1,036` rows, `57 MB` processed `.npz`, `6/6` tests passing)
* [x] Visually spot-check the 8 cross-class conflict clusters (all confirmed genuine duplicates) + emit `outputs/figures/stage1_dedup_audit.png` & `stage1_conflict_samples.png`

## Phase 3: Stage 2 — Despeckle-First Restoration & Exp 1/2 Baselines
**Goal:** Implement homomorphic Log-Wiener + Haar DWT BayesShrink restoration, inverted-order ablation, and classical speckle filter baselines.
* [x] Implement `src/stage2_restore.py` with `ln(I+ε) → 5×5 Wiener → Haar DWT BayesShrink → IDWT → exp − ε → CLAHE (8×8)` (incl. zero-subband NaN guard in BayesShrink)
* [x] Implement Lee, Frost, and SRAD baselines plus inverted `CLAHE → Despeckle` pipeline
* [x] Benchmark no-reference ENL, EPI, CNR on BUSI/BrEaST (`n=871`, lesions `n=777`) and PSNR/SSIM on synthetic multiplicative Gamma speckle (`L ∈ {4, 8, 16}`, `n=100` stratified)
* [x] Save `871` restored `256×256` `.npz` artifacts (`125 MB`), `outputs/tables/exp1_*.csv`, `outputs/figures/exp1_despeckle_grid.png`, and `outputs/figures/exp2_order_ablation.png` (`10/10` unit tests passing)

## Phase 4: Stage 3 — Adaptive Watershed & Guarded ROI Partitioning (`m = 4 px`)
**Goal:** Produce Auto-Watershed ROI masks, GT-ROI tracks, corner-clamped `m = 4 px` guard boxes `B_guard` / `M_NROI`, and unified handoff bundles for Stages 4–5.
* [x] Implement `src/stage3_segment.py` (Gaussian adaptive threshold `blockSize=35`, valid-sector mask, open `disk(3)`, close `disk(5)`, distance-transform watershed; fixed `(64, 64, 128, 128)` for Normal)
* [x] Implement corner-clamped `B_guard` (`x1=max(0, x-4), ...`) and `M_NROI` outside `B_guard`
* [x] Export `871` unified handoff bundles (`217 MB`) under `data/processed/bundles/{BUSI,BrEaST}/<scan_id>.npz` matching teammate handoff schema (`float32` images, `uint8` masks, `int32` boxes)
* [x] Report Auto-ROI Dice/IoU vs. GT-ROI (`outputs/tables/exp2_seg_dice.csv`: ALL mean Dice `0.1437`, IoU `0.0982`, `0` fallbacks, median NROI `0.939` Auto / `0.895` GT) + top-border collisions (`2` Auto / `6` GT)
* [x] Generate `outputs/figures/exp2_roi_guard_overlay.png` + `tests/test_stage3_segment.py`

## Phase 4b: Exp 4 Attack Engine (Mayur's Final Deliverable)
**Goal:** Provide deterministic, strictly in-memory telemedicine attack & quadrant-tamper suite for HariPrannav's Stage 5 verifier.
* [x] Implement `src/attacks.py` exposing `apply_attack_suite(img_wm, bbox, seed=42)` (`16` attacks: clean, JPEG QF 90/75/50 in-memory, Gauss σ `0.01–0.03`, single/combo quadrant copy-move & lesion erasure)
* [x] Smoke-test CLI on `busi_malignant_013` + emit `outputs/figures/exp4_attack_grid.png` & `outputs/attacks_smoke_summary.json`
* [x] Verify `tests/test_attacks.py` (zero collateral edits outside flagged quadrants; full suite **`15/15` passing in `2.460s`**)

## Phase 5: Stage 4 — Radiomic ML & Whole-Image CNN Baselines
**Goal:** Build leakage-free 3-class and 2-class CAD models evaluated on both Auto-ROI and GT-ROI tracks.
* [ ] Implement `src/stage4_cad.py` with GLCM (`d=[1,2]`, 4 angles) and rotation-invariant LBP (`P=16, R=2`)
* [ ] Enforce strict feature gating: texture-only for 3-class BUSI; texture + geometric descriptors for 2-class BUSI & BrEaST
* [ ] Train class-weighted XGBoost (with strictly inside-fold SMOTE comparison) and whole-image CPU CNN (4-block CNN / MobileNetV2)
* [ ] Save per-fold unwatermarked predictions & checkpoints for Exp 2 and Exp 3 pairing

## Phase 6: Stage 5 — Full-Image vs. Guarded-NROI DWT Watermarking & Attack Suite
**Goal:** Implement blind-recoverable 2-level Haar DWT watermarking (Algorithms 4) and run the telemedicine attack & tamper suite.
* [ ] Implement `src/stage5_watermark.py` (64-bit repetition-coded `(x, y, w, h, PatientID)` top-border header + `2×2` quadrant 16-bit semi-fragile DCT pHash in `LH2`/`HL2`, plus optional SHA-256 lossless mode)
* [ ] Implement Full-Image DWT baseline mode alongside Guarded-NROI DWT mode
* [ ] Run attack suite: JPEG (QF 90, 75, 50), Gaussian noise (`σ = 0.01–0.03`), quadrant copy-move splicing & lesion erasure (Exp 4)
* [ ] Measure PSNR, SSIM, payload bits/bpp, BER/NC, tamper TPR/FPR, and emit `outputs/figures/exp4_tamper_localization.png`

## Phase 7: Statistical Equivalence, Review II & Final Portfolio Polish
**Goal:** Execute paired equivalence tests across clean vs. watermarked CAD models and finalize publication/portfolio deliverables.
* [ ] Implement `src/eval_stats.py`: paired 95% CIs, TOST (`±2%` and `±3%`), McNemar's test across XGBoost & CNN on BUSI CV and BrEaST external test (Exp 3)
* [ ] Generate `outputs/figures/exp3_tost_equivalence.png` and summary CSV/LaTeX tables
* [ ] Update `PRD.md`, `Architecture.md`, `README.md`, and `RUNBOOK.md` with verified final metrics (zero placeholders)
* [ ] Append `# Engineering Retrospective` to `DEVLOG.md` and create `INTERVIEW_GUIDE.md`
* [ ] Ask user before cleaning up AI workflow scratch files (`UPDATE_PROMPT.md`, `Rules.md`, `Memory.md`, `Phases.md`)
