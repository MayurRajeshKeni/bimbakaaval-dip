*Instructions for AI Assistant (Antigravity): Always read this file at the start of a session and update it at the end of a session. Do not overwrite historical completed tasks, append to them.*

## 🧠 Current Status
- **Project Phase:** Phase 1 & Phase 2 (Stage 1 Ingest) Complete → Ready to start Phase 3 (`src/stage2_restore.py`)
- **Last Updated:** 2026-12-22

## ✅ Completed Tasks
- Initial repo scaffold & CPU-only PyTorch pinned in `requirements.txt` (commit `129520a`, `.venv` Python `3.14.4`).
- Read and extracted [BimbaKaaval_BCSE403L_Review1_Report_Final.docx](docs/BimbaKaaval_BCSE403L_Review1_Report_Final.docx) (note: actual filename is `*_Final.docx`, not `*_v2.docx`).
- Read-only audit of `data/raw/kaggle_BUSI_dataset.zip`: 780 base images (437 benign, 210 malignant, 133 normal), 798 masks, 1,578 PNGs, 17 multi-mask cases (16 benign incl. 3-mask `benign (195)`, 1 malignant `malignant (53)`), mixed mask modes (`663` mode `'1'`, `133` `'RGB'` normal, `2` `'RGBA'`), 16 non-grayscale RGB images, 0 size mismatches.
- Read-only audit of `data/raw/BrEaST-Lesions_USG-images_and_masks-Dec-15-2023.zip`: 256 cases (`case001`–`case256`), 522 PNGs, **0 non-PNG files** (clinical `.xlsx` missing!), 252 `_tumor` masks, 14 `_other*` masks across 7 cases, 4 maskless normal cases (`case045`, `case061`, `case209`, `case213`), all images `RGBA` (alpha in `{0,2,3,4,6,255}`, 163/256 with `R!=G` or `G!=B`), `case010_tumor.png` alpha=`75` (RGB strictly `{0,255}`).
- Duplicate & pHash simulation on BUSI: 1 exact SHA-256 cross-class duplicate (`benign (433)` == `malignant (145)`); union-find retained counts: `T_dup=0` → `735` (3 conflict comps), `T_dup=2` → `653` (7 conflict comps), `T_dup=4` → `619` (`332` benign, `193` malignant, `94` normal; 8 conflict comps / 18 dropped), `T_dup=6` → `598` (8 conflict comps — plateaued at 4).
- Locked Stage 1 design decisions: read directly from zips (leaving `data/raw/` untouched), `T_dup = 4` (configurable CLI flag), drop all members of cross-class colliding clusters, deterministic lowest-ID representative for same-class clusters, union BUSI multi-masks into single binary `gt_mask_u8`, corner-clamp `B_guard` (`m = 4 px`).
- Created full Prahari-style documentation suite: `PRD.md`, `Architecture.md`, `Design.md`, `RUNBOOK.md`, `README.md`, `Phases.md`, `Rules.md`, `Memory.md`, `DEVLOG.md`, `UPDATE_PROMPT.md` (skipped `<frontend-dir>/README.md` since CLI-only).
- Verified `data/raw/BrEaST-Lesions-USG-clinical-data-Dec-15-2023.xlsx` (`256 × 21`, `154` benign / `98` malignant / `4` normal, `7` `&`-delimited `Mask_other_filename` rows matching zip 100%, `0` duplicate filenames).
- Implemented and ran `src/stage1_ingest.py` (`--t-dup 4 --guard-margin 4 --seed 42`): emitted `1,036` compressed `.npz` archives (`57 MB`), `data/splits/manifest.csv`, `outputs/stage1_summary.json`, `outputs/figures/stage1_dedup_audit.png`, and `outputs/figures/stage1_conflict_samples.png`.
- Verified `tests/test_stage1_ingest.py`: **`6/6` tests passing in `2.315s`** (row counts, multi-masks, BrEaST labels/exclusions, zero cross-fold pHash leakage `d <= 4`, corner-clamped `B_guard`, `.npz` schema & edge cases).
- Visually inspected `stage1_conflict_samples.png` (all 8 conflict clusters / 18 dropped scans confirmed genuine duplicate images with conflicting labels) and fixed legend spacing in panel (c) of `stage1_dedup_audit.png`.
- Early Stage 5 risk logged: `4` retained lesion scans have `gt_bbox_area_frac > 0.65` (`busi_malignant_164`: `0.727`, `busi_malignant_165`: `0.679`, `busi_benign_141`: `0.677`, `busi_malignant_031`: `0.667`) and `6` have `guard_bbox_y == 0` (top-border header collision check needed in Stage 5).

## 🚧 Active File / Current Focus
- Stage 1 (`src/stage1_ingest.py`) is complete, tested (`6/6` OK), documented, and ready for Stage 2 (`src/stage2_restore.py`: despeckle-first homomorphic restoration, inverted `CLAHE → Despeckle`, Lee/Frost/SRAD baselines, ENL/EPI/CNR & synthetic-speckle PSNR/SSIM).

## 🎯 Next Steps (Immediate)
1. Implement `src/stage2_restore.py` and run Exp 1 (Raw vs Lee vs Frost vs SRAD vs Log-Wiener+Haar BayesShrink+CLAHE) and Exp 2 order ablation (`CLAHE → Despeckle` vs `Despeckle → CLAHE`).
2. Write unit tests for Stage 2 (`tests/test_stage2_restore.py`) verifying deterministic output shapes, finite values, and saved restored `.npz` shards.
3. Proceed to Stage 3 (`src/stage3_segment.py`) keeping note of the `4` oversized GT bboxes and `6` top-border guard collisions for Stage 5.

## 📝 Developer Notes & Context
- **Environment:** WSL2 (Linux), CPU-only, `.venv` Python `3.14.4`. Always run scripts with `.venv/bin/python` (or `source .venv/bin/activate`).
- **Immutability:** Never modify or delete files inside `data/raw/`. Note `:Zone.Identifier` sidecars are harmless Windows download metadata.
- **BrEaST Mask Gotcha:** `case010_tumor.png` has alpha `75`, so always parse BrEaST masks from RGB (`R > 127`), never alpha.
- **Report Filename:** Actual report is `docs/BimbaKaaval_BCSE403L_Review1_Report_Final.docx` (referenced earlier as `*_v2.docx`).
- **Algorithm 2 Fix:** Report line 10 clamps `w + 2m` directly; code must clamp corners `(x1, y1, x2, y2)` instead.
- **Session Wrap-Up:** Always follow `UPDATE_PROMPT.md` at the end of every session to update `Memory.md`, `DEVLOG.md`, and `Phases.md`.
